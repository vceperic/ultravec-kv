#!/usr/bin/env python3
"""Run the frozen RTX 5090 production-validation campaign (configs/campaign-production-5090.json).

The runner is deliberately fail-closed and restartable.  Every independently
repeatable point is committed with an atomic JSON rename; ``--resume`` skips
only checkpoints whose campaign, source, and environment identity exactly
matches the current invocation.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import subprocess
import threading
import time
from typing import Any, Iterable, Iterator
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN = ROOT / "configs/campaign-production-5090.json"
BACKENDS = {"bf16", "ultravec"}
ULTRAVEC_LAYOUTS = {
    "g128": {
        "cache_dtype": "ultravec_k8v4g128_v3",
        "config": "configs/layout-k8v4g128-d128.json",
        "profile": "k8v4g128",
        "ptx_stem": "ultravec_k8v4g128_d128",
        "value_group_size": 128,
        "transform": "none",
    },
    "g16": {
        "cache_dtype": "ultravec_k8v4g16_v4",
        "config": "configs/layout-k8v4g16-d128.json",
        "profile": "k8v4g16",
        "ptx_stem": "ultravec_k8v4g16_d128",
        "value_group_size": 16,
        "transform": "none",
    },
    "h128": {
        "cache_dtype": "ultravec_k8v4h128_v5",
        "config": "configs/layout-k8v4h128-d128.json",
        "profile": "k8v4h128",
        "ptx_stem": "ultravec_k8v4h128_d128",
        "value_group_size": 128,
        "transform": "h128",
    },
    "h128k": {
        "cache_dtype": "ultravec_k8v4h128k_v6",
        "config": "configs/layout-k8v4h128k-d128.json",
        "profile": "k8v4h128k",
        "ptx_stem": "ultravec_k8v4h128k_d128",
        "value_group_size": 128,
        "transform": "h128k",
    },
    "sh128k": {
        "cache_dtype": "ultravec_k8v4sh128k_v7",
        "config": "configs/layout-k8v4sh128k-d128.json",
        "profile": "k8v4sh128k",
        "ptx_stem": "ultravec_k8v4sh128k_d128",
        "value_group_size": 128,
        "transform": "sh128k",
    },
    "h128s8": {
        "cache_dtype": "ultravec_k8v4h128s8_v8",
        "config": "configs/layout-k8v4h128s8-d128.json",
        "profile": "k8v4h128s8",
        "ptx_stem": "ultravec_k8v4h128s8_d128",
        "value_group_size": 128,
        "transform": "h128s8",
    },
    "h128s8i5": {
        "cache_dtype": "ultravec_k8v4h128s8i5_v10",
        "config": "configs/layout-k8v4h128s8i5-d128.json",
        "profile": "k8v4h128s8i5",
        "ptx_stem": "ultravec_k8v4h128s8i5_d128",
        "value_group_size": 128,
        "transform": "h128s8i5",
    },
}
AUTO_DISPATCH_SPLITS = {1, 2, 4, 8, 16, 32}
# ``return_token_ids`` includes every prompt token ID in the first streamed
# completion event.  A 32K integer prompt is larger than aiohttp's default
# 128 KiB StreamReader line limit, so reserve a bounded buffer for that one
# SSE line.  Four MiB leaves ample room for future vocabulary growth while
# keeping the per-connection bound explicit.
SOAK_STREAM_READ_BUFSIZE = 4 * 1024 * 1024
QUALITY_SHORT_PROMPTS = [
    ("Complete precisely: The quick brown fox jumps over the", "lazy dog"),
    ("Explain in one sentence why the sky appears blue.", "blue"),
    ("What is 37 * 19? Answer with the number only.", "703"),
    ("Write a Python expression that reverses the string s.", "[::-1]"),
    ("Translate to French: The library closes at six.", "bibliothèque"),
    (
        "Name the process by which plants convert light into chemical energy.",
        "photosynthesis",
    ),
    ("Continue this sequence with one number: 2, 3, 5, 8, 13,", "21"),
    ("Give one concise difference between TCP and UDP.", "connection"),
]
ERROR_PATTERNS = re.compile(
    r"(?:Traceback \(most recent call last\)|CUDA error|out of memory|"
    r"EngineCore failed|ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9])",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_gzip_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as output:
        json.dump(value, output, sort_keys=True, separators=(",", ":"))
    os.replace(temporary, path)


def percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[round((len(ordered) - 1) * fraction)]


def repeated_prompt_variant(
    prompt_ids: list[int], cycle: int, mutation_begin: int, tokenizer_size: int
) -> list[int]:
    if cycle == 0:
        return prompt_ids
    output = list(prompt_ids)
    for position in range(mutation_begin, len(output), 16):
        output[position] = (
            output[position] + cycle * 104729 + position // 16
        ) % tokenizer_size
    return output


def quality_prompts() -> list[dict[str, str]]:
    prompts = [
        {"prompt": prompt, "expected": expected}
        for prompt, expected in QUALITY_SHORT_PROMPTS
    ]
    for index, code in enumerate(("ORCHID-7319", "COBALT-2846", "EMBER-9052")):
        lines = [
            f"Archive line {line}: ordinary calibration record {line % 17}."
            for line in range(640)
        ]
        lines[97 + index * 181] = f"The unique access code is {code}."
        prompts.append(
            {
                "prompt": "\n".join(lines)
                + "\nQuestion: What is the unique access code? Answer with only the code.",
                "expected": code,
            }
        )
    return prompts


def fetch_json(
    url: str, *, payload: dict[str, object] | None = None, timeout: int = 900,
    allow_empty: bool = False,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode()
    headers = {} if body is None else {"Content-Type": "application/json"}
    with request.urlopen(
        request.Request(url, data=body, headers=headers), timeout=timeout
    ) as response:
        response_body = response.read()
        if allow_empty and not response_body.strip():
            return {}
        return json.loads(response_body)


def fetch_bytes(url: str, *, timeout: int = 30) -> bytes:
    with request.urlopen(url, timeout=timeout) as response:
        return response.read()


def wait_ready(base_url: str, process: subprocess.Popen[bytes], timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with {process.returncode}")
        try:
            fetch_bytes(f"{base_url}/health")
            return
        except (error.URLError, TimeoutError):
            time.sleep(1)
    raise TimeoutError(f"vLLM was not healthy after {timeout}s")


def stop_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def next_server_attempt(server_dir: Path) -> int:
    attempts = [
        int(path.stem.removeprefix("server-attempt-"))
        for path in server_dir.glob("server-attempt-*.log")
        if path.stem.removeprefix("server-attempt-").isdigit()
    ]
    return max(attempts, default=0) + 1


def gpu_free_mib() -> int:
    completed = subprocess.run(
        [
            "nvidia-smi", "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True, capture_output=True, check=True,
    )
    rows = completed.stdout.splitlines()
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one NVIDIA GPU, found {rows!r}")
    return int(rows[0].strip())


def run_text(command: list[str], *, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        command, env=env, text=True, capture_output=True, check=True
    ).stdout.strip()


def relevant_source_hash() -> tuple[str, list[dict[str, str]]]:
    paths: list[Path] = []
    for relative in ("scripts", "kernels", "integrations/vllm", "src"):
        directory = ROOT / relative
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix in {
                ".py", ".cu", ".h", ".rs", ".toml", ".json"
            } and "__pycache__" not in path.parts and "build" not in path.parts:
                paths.append(path)
    for relative in ("Cargo.toml", "Cargo.lock"):
        paths.append(ROOT / relative)
    records = [
        {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
        for path in sorted(set(paths))
    ]
    return sha256_bytes(canonical_json(records)), records


def runtime_environment(
    config: dict[str, Any], ultravec_layout: str = "g128"
) -> tuple[dict[str, str], dict[str, Any]]:
    if ultravec_layout not in ULTRAVEC_LAYOUTS:
        raise ValueError(f"unknown UltraVec layout: {ultravec_layout}")
    layout = ULTRAVEC_LAYOUTS[ultravec_layout]
    runtime = config["runtime"]
    # The campaign names the frozen vLLM environment by placeholder; its location
    # comes from the environment, so the artifact carries no machine path.
    venv = Path(os.path.expandvars(runtime["venv"]))
    vllm_source = Path(os.path.expandvars(runtime["vllm_source"]))
    for name, value in (("ULTRAVEC_VLLM_VENV", venv), ("ULTRAVEC_VLLM_SOURCE", vllm_source)):
        if "${" in str(value):
            raise RuntimeError(f"{name} is not set; the campaign's runtime paths are placeholders")
    python = venv / "bin/python"
    executable = venv / "bin/vllm"
    if not python.is_file() or not executable.is_file():
        raise RuntimeError(f"incomplete native vLLM environment at {venv}")
    if not (vllm_source / "vllm/_C.abi3.so").is_file():
        raise RuntimeError(f"incomplete vLLM source build at {vllm_source}")
    torch_libs = list((venv / "lib").glob("python*/site-packages/torch/lib"))
    # The measurement host's system site-packages; ULTRAVEC_NVIDIA_PACKAGES names
    # another location (and lets the tests run on a host without one).
    nvidia_root = Path(os.environ.get("ULTRAVEC_NVIDIA_PACKAGES", "/usr/local/lib/python3.12/dist-packages/nvidia"))
    dependency_libs = [
        nvidia_root / component / "lib"
        for component in ("cudnn", "cusparselt", "nccl", "nvshmem")
    ]
    if len(torch_libs) != 1 or not all(path.is_dir() for path in dependency_libs):
        raise RuntimeError("native Torch dependency libraries are incomplete")
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_HOME": "/usr/local/cuda-12.8",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "LD_LIBRARY_PATH": os.pathsep.join(
                [
                    str(torch_libs[0]), "/usr/local/cuda-12.8/lib64",
                    *(str(path) for path in dependency_libs),
                    environment.get("LD_LIBRARY_PATH", ""),
                ]
            ).rstrip(os.pathsep),
            "PYTHONPATH": os.pathsep.join(
                [str(vllm_source), environment.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep),
            "VLLM_PLUGINS": "ultravec_kv",
            "VLLM_SERVER_DEV_MODE": "1",
            "ULTRAVEC_KV_VALUE_GROUP_SIZE": str(layout["value_group_size"]),
            "ULTRAVEC_KV_TRANSFORM": str(layout["transform"]),
        }
    )
    origin = run_text(
        [
            str(python), "-c",
            "import torch,vllm; print(torch.__version__); print(vllm.__file__)",
        ],
        env=environment,
    ).splitlines()
    source_package = str((vllm_source / "vllm").resolve()) + os.sep
    if not any(source_package in line for line in origin):
        raise RuntimeError(f"vLLM did not resolve to the pinned source: {origin}")
    vllm_revision = run_text(["git", "-C", str(vllm_source), "rev-parse", "HEAD"])
    vllm_diff = subprocess.run(
        ["git", "-C", str(vllm_source), "diff", "--binary", "HEAD"],
        capture_output=True, check=True,
    ).stdout
    details = {
        "torch_and_vllm_origin": origin,
        "vllm_revision": vllm_revision,
        "vllm_diff_sha256": sha256_bytes(vllm_diff),
        "nvcc": run_text(["/usr/local/cuda-12.8/bin/nvcc", "--version"]),
        "driver": run_text(
            [
                "nvidia-smi", "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ]
        ),
        "ultravec_layout": ultravec_layout,
        "ultravec_cache_dtype": layout["cache_dtype"],
        "ptx": [
            {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for path in sorted((ROOT / "kernels/build").glob("*sm_120.ptx"))
        ],
    }
    details["models"] = {}
    for name, model in config["models"].items():
        source = model_source(model)
        required = [source / "config.json", source / "tokenizer.json"]
        if not all(path.is_file() for path in required):
            raise RuntimeError(f"pinned model snapshot is incomplete: {source}")
        details["models"][name] = {
            "id": model["id"], "revision": model["revision"],
            "files": [
                {"name": path.name, "sha256": sha256_file(path)}
                for path in required
            ],
        }
    details["sha256"] = sha256_bytes(canonical_json(details))
    return environment, details


def validate_campaign(config: dict[str, Any]) -> None:
    if config.get("schema_version") != 1 or config.get("status") != "frozen":
        raise ValueError("campaign must be schema version 1 and frozen")
    if set(config["backends"]) != BACKENDS:
        raise ValueError("campaign must pair bf16 and ultravec backends")
    seeds = config["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("campaign requires three distinct seeds")
    limit = config["runtime"]["max_model_len"]
    for family in config["matrix"]["long_generation"]:
        if family["prompt_tokens"] + family["output_tokens"] > limit:
            raise ValueError(f"matrix family exceeds model window: {family['name']}")
    saturation = config["matrix"]["unique_saturation"]
    if saturation["prompt_tokens"] + saturation["output_tokens"] > limit:
        raise ValueError("unique saturation point exceeds model window")
    soak = config["soak"]
    if soak["prompt_tokens"] + soak["output_tokens"] > limit:
        raise ValueError("soak point exceeds model window")
    quality_utilization = config["quality"]["gpu_memory_utilization"]
    if not 0 < quality_utilization <= config["runtime"]["gpu_memory_utilization"]:
        raise ValueError(
            "quality gpu memory utilization must be positive and no greater "
            "than the performance reservation"
        )
    for name in config["quality"]["models"]:
        model = config["models"][name]
        model_limit = model.get("max_model_len", limit)
        # Prompt-logprob scoring generates one token to force the server to
        # return prompt statistics, so the prompt must leave one position.
        if model["quality_tokens"] + 1 > model_limit:
            raise ValueError(f"quality window exceeds model limit: {name}")


def hub_cache() -> Path:
    """The Hugging Face hub cache, resolved as huggingface_hub resolves it."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def model_source(model: dict[str, Any]) -> Path:
    return hub_cache() / model["source_cache_repo"] / "snapshots" / model["revision"]


def parse_skip_layer_specs(values: list[str]) -> dict[str, tuple[int, ...]]:
    """Parse repeatable MODEL:LAYER specs without hiding policy in the env."""
    output: dict[str, set[int]] = {}
    for value in values:
        model_name, separator, layer_text = value.partition(":")
        if not separator or not model_name or not layer_text:
            raise ValueError(
                "--ultravec-skip-layer must use MODEL:LAYER, for example qwen7:27"
            )
        try:
            layer = int(layer_text)
        except ValueError as failure:
            raise ValueError(
                f"skip layer is not an integer: {value}"
            ) from failure
        if layer < 0:
            raise ValueError(f"skip layer must be non-negative: {value}")
        output.setdefault(model_name, set()).add(layer)
    return {
        model_name: tuple(sorted(layers))
        for model_name, layers in sorted(output.items())
    }


def validate_skip_layers(
    config: dict[str, Any], skip_layers: dict[str, tuple[int, ...]]
) -> None:
    for model_name, layers in skip_layers.items():
        if model_name not in config["models"]:
            raise ValueError(f"unknown skip-layer model: {model_name}")
        model_config = json.loads(
            (model_source(config["models"][model_name]) / "config.json").read_text(
                encoding="utf-8"
            )
        )
        layer_count = int(model_config["num_hidden_layers"])
        invalid = [layer for layer in layers if layer >= layer_count]
        if invalid:
            raise ValueError(
                f"skip layers outside {model_name}'s {layer_count} layers: "
                f"{invalid}"
            )


def ensure_kernel_profiles(
    config: dict[str, Any], ultravec_layout: str = "g128"
) -> None:
    """Build every dispatchable PTX profile before freezing the environment."""
    if ultravec_layout not in ULTRAVEC_LAYOUTS:
        raise ValueError(f"unknown UltraVec layout: {ultravec_layout}")
    selected = ULTRAVEC_LAYOUTS[ultravec_layout]
    source = ROOT / "kernels/src/ultravec_q4_d128.cu"
    layout = ROOT / str(selected["config"])
    # Auto dispatch and private-tail planning select any power of two up to 32
    # (planner.plan_splits), and the two-pass path moves to S64 or S96 when those
    # profiles are loaded (Runtime.attention); the sanitizer cells and
    # matrix.split_fallback supply the rest.
    # An optional profile built from other sources loads successfully but may
    # lack a required dispatch symbol, so every required profile whose manifest does
    # not match the current source and layout is rebuilt.
    required_splits = AUTO_DISPATCH_SPLITS | {
        int(case["splits"])
        for case in config["sanitizers"]["scalar_branches"]
    } | {int(value) for value in config["matrix"]["split_fallback"]}
    for splits in sorted(required_splits):
        suffix = "" if splits == 16 else f"_s{splits}"
        ptx = ROOT / (
            f"kernels/build/{selected['ptx_stem']}{suffix}_sm_120.ptx"
        )
        profile_suffix = "" if splits == 16 else f"-s{splits}"
        manifest = ROOT / (
            f"kernels/build/manifest-{selected['profile']}{profile_suffix}.json"
        )
        current = False
        if ptx.is_file() and manifest.is_file():
            record = json.loads(manifest.read_text(encoding="utf-8"))
            current = (
                record.get("source_sha256") == sha256_file(source)
                and record.get("config_sha256") == sha256_file(layout)
                and record.get("ptx_sha256") == sha256_file(ptx)
                and record.get("attention_splits") == splits
            )
        if current:
            continue
        environment = os.environ.copy()
        environment["CUDA_HOME"] = "/usr/local/cuda-12.8"
        environment["ULTRAVEC_PTXAS"] = "/usr/local/cuda-12.8/bin/ptxas"
        subprocess.run(
            [
                str(Path(config["runtime"]["venv"]) / "bin/python"),
                str(ROOT / "kernels/build.py"),
                "--profile", f"{selected['profile']}{profile_suffix}",
                "--allow-tool-drift",
            ],
            cwd=ROOT, env=environment, check=True,
        )


@dataclass(frozen=True)
class MatrixPoint:
    family: str
    model: str
    prompt_tokens: int
    output_tokens: int
    concurrency: int
    layout: str
    requests: int
    suffix_tokens: int
    repetition: int
    seed: int

    @property
    def key(self) -> str:
        return (
            f"{self.family}-{self.layout}-p{self.prompt_tokens}-"
            f"o{self.output_tokens}-c{self.concurrency}-r{self.repetition}"
        )


def matrix_points(config: dict[str, Any]) -> list[MatrixPoint]:
    output: list[MatrixPoint] = []
    seeds = config["seeds"]
    families = [
        *config["matrix"]["long_generation"],
        config["matrix"]["unique_saturation"],
    ]
    for family in families:
        for layout in family["layouts"]:
            for concurrency in family["concurrency"]:
                request_spec = family["requests"]
                requests = (
                    max(32, 2 * concurrency)
                    if isinstance(request_spec, str)
                    else int(request_spec)
                )
                suffix = (
                    int(family.get("shared_suffix_tokens", 0))
                    if layout == "shared" else int(family["prompt_tokens"])
                )
                for repetition, seed in enumerate(seeds):
                    output.append(
                        MatrixPoint(
                            family=family["name"], model=family["model"],
                            prompt_tokens=int(family["prompt_tokens"]),
                            output_tokens=int(family["output_tokens"]),
                            concurrency=concurrency, layout=layout,
                            requests=requests, suffix_tokens=suffix,
                            repetition=repetition, seed=seed,
                        )
                    )
    return output


class NvmlSampler:
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.energy_begin: int | None = None
        self.energy_end: int | None = None

    @staticmethod
    def _handle() -> tuple[Any, Any]:
        import pynvml

        pynvml.nvmlInit()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)

    @staticmethod
    def _energy(pynvml: Any, handle: Any) -> int | None:
        try:
            return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
        except Exception:
            return None

    def start(self) -> None:
        pynvml, handle = self._handle()
        self.energy_begin = self._energy(pynvml, handle)

        def sample() -> None:
            while not self._stop.is_set():
                try:
                    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    self.samples.append(
                        {
                            "monotonic_seconds": time.monotonic(),
                            "memory_used_mib": memory.used / 1024**2,
                            "power_watts": pynvml.nvmlDeviceGetPowerUsage(handle) / 1000,
                            "temperature_c": float(
                                pynvml.nvmlDeviceGetTemperature(
                                    handle, pynvml.NVML_TEMPERATURE_GPU
                                )
                            ),
                            "gpu_utilization_percent": float(utilization.gpu),
                        }
                    )
                finally:
                    self._stop.wait(self.interval)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.interval * 2))
        pynvml, handle = self._handle()
        self.energy_end = self._energy(pynvml, handle)

    def report(self) -> dict[str, Any]:
        energy = None
        if self.energy_begin is not None and self.energy_end is not None:
            energy = (self.energy_end - self.energy_begin) / 1000
        return {"energy_joules": energy, "samples": self.samples}


class CampaignRunner:
    def __init__(
        self,
        config_path: Path,
        output: Path,
        *,
        resume: bool,
        dry_run: bool,
        soak_seconds_override: int | None,
        skip_layers: dict[str, tuple[int, ...]] | None = None,
        ultravec_layout: str = "g128",
        safetensors_load_strategy: str | None = None,
    ):
        self.config_path = config_path.resolve()
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        validate_campaign(self.config)
        # The campaign files name the vLLM environment and source tree by variable
        # (${ULTRAVEC_VLLM_VENV}, ${ULTRAVEC_VLLM_SOURCE}); resolve them once so every
        # build, server, sanitizer and tuning launch sees real paths.
        for key in ("venv", "vllm_source"):
            value = os.path.expandvars(self.config["runtime"][key])
            if "${" in value:
                raise RuntimeError(f"set the environment variable in {self.config['runtime'][key]}")
            self.config["runtime"][key] = value
        self.output = output.resolve()
        self.resume = resume
        self.dry_run = dry_run
        self.soak_seconds_override = soak_seconds_override
        self.skip_layers = skip_layers or {}
        if ultravec_layout not in ULTRAVEC_LAYOUTS:
            raise ValueError(f"unknown UltraVec layout: {ultravec_layout}")
        self.ultravec_layout = ultravec_layout
        self.safetensors_load_strategy = safetensors_load_strategy
        validate_skip_layers(self.config, self.skip_layers)
        self.base_url = f"http://127.0.0.1:{self.config['runtime']['port']}"
        self.environment: dict[str, str] = {}
        self.identity: dict[str, Any] = {}

    def prepare(self) -> None:
        if self.output.exists() and not self.resume:
            raise FileExistsError(f"output exists; pass --resume: {self.output}")
        self.output.mkdir(parents=True, exist_ok=True)
        ensure_kernel_profiles(self.config, self.ultravec_layout)
        source_hash, source_files = relevant_source_hash()
        self.environment, environment_details = runtime_environment(
            self.config, self.ultravec_layout
        )
        self.identity = {
            "campaign_id": self.config["campaign_id"],
            "campaign_sha256": sha256_file(self.config_path),
            "source_sha256": source_hash,
            "environment_sha256": environment_details["sha256"],
            "soak_seconds_override": self.soak_seconds_override,
            "ultravec_layout": self.ultravec_layout,
            "ultravec_cache_dtype": ULTRAVEC_LAYOUTS[self.ultravec_layout][
                "cache_dtype"
            ],
            "ultravec_skip_layers": {
                name: list(layers) for name, layers in self.skip_layers.items()
            },
            "safetensors_load_strategy": self.safetensors_load_strategy,
        }
        manifest_path = self.output / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous.get("identity") != self.identity:
                raise RuntimeError(
                    "resume identity mismatch; campaign, source, model, or "
                    "environment changed"
                )
        else:
            atomic_json(
                manifest_path,
                {
                    "schema_version": 1,
                    "status": "running",
                    "created_at": utc_now(),
                    "campaign": self.config,
                    "campaign_path": str(self.config_path),
                    "identity": self.identity,
                    "source_files": source_files,
                    "environment": environment_details,
                    "phases": {},
                },
            )

    def update_manifest(self, phase: str, status: str, **extra: object) -> None:
        path = self.output / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["phases"][phase] = {
            "status": status, "updated_at": utc_now(), **extra
        }
        statuses = [entry["status"] for entry in manifest["phases"].values()]
        manifest["status"] = "failed" if "failed" in statuses else "running"
        atomic_json(path, manifest)

    def checkpoint_path(self, phase: str, backend: str, key: str) -> Path:
        return self.output / "checkpoints" / phase / backend / f"{key}.json"

    def checkpoint_done(self, phase: str, backend: str, key: str) -> bool:
        path = self.checkpoint_path(phase, backend, key)
        if not path.is_file():
            return False
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("identity") != self.identity:
            raise RuntimeError(f"checkpoint identity mismatch: {path}")
        for digest_key, relative_key in (
            ("raw_result_sha256", "raw_result"),
            ("stdout_sha256", "stdout"),
            ("report_sha256", "report"),
            ("log_sha256", "log"),
        ):
            if digest_key not in value:
                continue
            artifact = self.output / value[relative_key]
            if not artifact.is_file() or sha256_file(artifact) != value[digest_key]:
                raise RuntimeError(f"checkpoint artifact drift: {artifact}")
        return value.get("status") == "pass"

    def save_checkpoint(
        self, phase: str, backend: str, key: str, value: dict[str, Any]
    ) -> None:
        atomic_json(
            self.checkpoint_path(phase, backend, key),
            {"identity": self.identity, "completed_at": utc_now(), **value},
        )

    def require_gpu(self) -> None:
        required = int(self.config["hardware"]["minimum_free_gpu_gib"] * 1024)
        free = gpu_free_mib()
        if free < required:
            raise RuntimeError(
                f"GPU is busy: {free / 1024:.2f} GiB free; "
                f"need {required / 1024:.2f} GiB"
            )

    @contextmanager
    def server(self, phase: str, backend: str, model_name: str) -> Iterator[Path]:
        self.require_gpu()
        runtime = self.config["runtime"]
        model = self.config["models"][model_name]
        server_dir = self.output / "servers" / phase / model_name / backend
        server_dir.mkdir(parents=True, exist_ok=True)
        attempt = next_server_attempt(server_dir)
        log_path = server_dir / f"server-attempt-{attempt:03d}.log"
        max_batched = model["max_num_batched_tokens"] if phase == "quality" else 8192
        max_model_len = model.get("max_model_len", runtime["max_model_len"])
        gpu_memory_utilization = (
            self.config["quality"]["gpu_memory_utilization"]
            if phase == "quality"
            else runtime["gpu_memory_utilization"]
        )
        command = [
            str(Path(runtime["venv"]) / "bin/vllm"), "serve", model["id"],
            "--revision", model["revision"], "--dtype", "bfloat16",
            "--max-model-len", str(max_model_len),
            "--block-size", str(runtime["block_size"]),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--max-num-seqs", str(runtime["max_num_seqs"]),
            "--max-num-batched-tokens", str(max_batched),
            "--enable-prefix-caching", "--port", str(runtime["port"]),
        ]
        if self.safetensors_load_strategy is not None:
            command.extend(
                ["--safetensors-load-strategy", self.safetensors_load_strategy]
            )
        if model.get("disable_sliding_window"):
            command.append("--disable-sliding-window")
        if backend == "bf16":
            command.extend(["--kv-cache-dtype", "auto"])
        else:
            command.extend(
                [
                    "--kv-cache-dtype",
                    str(ULTRAVEC_LAYOUTS[self.ultravec_layout]["cache_dtype"]),
                    "--no-disable-cascade-attn",
                ]
            )
        skip_layers = self.skip_layers.get(model_name, ())
        if backend == "ultravec" and skip_layers:
            command.extend(
                [
                    "--kv-cache-dtype-skip-layers",
                    *(str(value) for value in skip_layers),
                ]
            )
        atomic_json(
            server_dir / f"command-attempt-{attempt:03d}.json",
            {"attempt": attempt, "command": command},
        )
        with log_path.open("xb") as log:
            process = subprocess.Popen(
                command, env=self.environment, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                wait_ready(self.base_url, process, runtime["startup_timeout_seconds"])
                yield log_path
                (server_dir / "metrics.txt").write_bytes(
                    fetch_bytes(f"{self.base_url}/metrics")
                )
            finally:
                stop_server(process)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if ERROR_PATTERNS.search(text):
            raise RuntimeError(f"server error found in {log_path}")
        metrics_path = server_dir / "metrics.txt"
        capacities = [
            int(value.replace(",", ""))
            for value in re.findall(r"GPU KV cache size:\s*([0-9,]+) tokens", text)
        ]
        atomic_json(
            server_dir / "summary.json",
            {
                "status": "clean", "command": command,
                "server_log": str(log_path.relative_to(self.output)),
                "server_log_sha256": sha256_file(log_path),
                "metrics": str(metrics_path.relative_to(self.output)),
                "metrics_sha256": sha256_file(metrics_path),
                "kv_cache_capacity_tokens": max(capacities, default=None),
            },
        )

    def reset_prefix_cache(self) -> None:
        # vLLM returns HTTP 200 with an empty body for this control endpoint.
        # Keep empty responses opt-in so inference endpoints still fail closed.
        fetch_json(
            f"{self.base_url}/reset_prefix_cache", payload={}, allow_empty=True
        )

    def run_matrix(self) -> None:
        points = matrix_points(self.config)
        if self.dry_run:
            for backend in self.config["backends"]:
                for point in points:
                    print(f"matrix/{backend}/{point.key}")
            return
        self.update_manifest("matrix", "running", points=len(points) * 2)
        try:
            by_model: dict[str, list[MatrixPoint]] = {}
            for point in points:
                by_model.setdefault(point.model, []).append(point)
            for backend in self.config["backends"]:
                for model_name, model_points in by_model.items():
                    pending = [
                        point for point in model_points
                        if not self.checkpoint_done("matrix", backend, point.key)
                    ]
                    if not pending:
                        continue
                    with self.server("matrix", backend, model_name) as log_path:
                        for point in pending:
                            self.reset_prefix_cache()
                            result_dir = self.output / "raw" / "matrix" / backend
                            result_dir.mkdir(parents=True, exist_ok=True)
                            result_name = f"{point.key}.json"
                            model = self.config["models"][model_name]
                            executable = Path(self.config["runtime"]["venv"]) / "bin/vllm"
                            prefix_tokens = (
                                point.prompt_tokens - point.suffix_tokens
                                if point.layout == "shared" else 0
                            )
                            command = [
                                str(executable), "bench", "serve",
                                "--backend", "vllm", "--base-url", self.base_url,
                                "--endpoint", "/v1/completions",
                                "--model", model["id"],
                                "--tokenizer", str(model_source(model)),
                                "--dataset-name", "random",
                                "--random-input-len", str(point.suffix_tokens),
                                "--random-prefix-len", str(prefix_tokens),
                                "--random-output-len", str(point.output_tokens),
                                "--random-range-ratio", "0",
                                "--num-prompts", str(point.requests),
                                "--max-concurrency", str(point.concurrency),
                                "--request-rate", "inf", "--temperature", "0",
                                "--ignore-eos", "--seed", str(point.seed),
                                "--save-result", "--save-detailed",
                                "--result-dir", str(result_dir),
                                "--result-filename", result_name,
                            ]
                            sampler = NvmlSampler()
                            sampler.start()
                            started = time.perf_counter()
                            completed = subprocess.run(
                                command, env=self.environment, text=True,
                                capture_output=True,
                            )
                            elapsed = time.perf_counter() - started
                            sampler.stop()
                            stdout_path = result_dir / f"{point.key}.stdout"
                            stdout_path.write_text(
                                completed.stdout + completed.stderr, encoding="utf-8"
                            )
                            if completed.returncode:
                                raise RuntimeError(
                                    f"matrix benchmark failed ({completed.returncode}): "
                                    f"{point.key}"
                                )
                            raw_path = result_dir / result_name
                            raw = json.loads(raw_path.read_text(encoding="utf-8"))
                            if raw.get("failed") or raw.get("completed") != point.requests:
                                raise RuntimeError(
                                    f"incomplete matrix point {point.key}: "
                                    f"completed={raw.get('completed')} failed={raw.get('failed')}"
                                )
                            self.save_checkpoint(
                                "matrix", backend, point.key,
                                {
                                    "status": "pass", "backend": backend,
                                    "point": point.__dict__, "command": command,
                                    "wall_seconds": elapsed,
                                    "metrics": {
                                        key: raw.get(key) for key in (
                                            "completed", "failed", "duration",
                                            "request_throughput", "output_throughput",
                                            "total_token_throughput", "mean_ttft_ms",
                                            "median_ttft_ms", "p99_ttft_ms",
                                            "mean_tpot_ms", "median_tpot_ms",
                                            "p99_tpot_ms", "mean_itl_ms",
                                            "median_itl_ms", "p99_itl_ms",
                                        )
                                    },
                                    "nvml": sampler.report(),
                                    "raw_result": str(raw_path.relative_to(self.output)),
                                    "raw_result_sha256": sha256_file(raw_path),
                                    "stdout": str(stdout_path.relative_to(self.output)),
                                    "stdout_sha256": sha256_file(stdout_path),
                                    "server_log": str(log_path.relative_to(self.output)),
                                },
                            )
            summary = self.summarize_matrix()
            if not summary["gates"]["unique_c16"]:
                summary["unique_split_fallback"] = self.run_unique_split_fallback()
            atomic_json(self.output / "matrix-summary.json", summary)
            self.update_manifest(
                "matrix", "pass", summary="matrix-summary.json",
                gates_pass=summary["gates_pass"],
            )
        except Exception as failure:
            self.update_manifest("matrix", "failed", failure=repr(failure))
            raise

    def run_unique_split_fallback(self) -> dict[str, Any]:
        """Sweep the configured fallback split counts (`matrix.split_fallback`) when the unique-prefix concurrency-16 gate fails."""
        saturation = self.config["matrix"]["unique_saturation"]
        batches = [8, 12, 16, 20, 24, 32]
        reports = []
        python = Path(self.config["runtime"]["venv"]) / "bin/python"
        for splits in self.config["matrix"]["split_fallback"]:
            key = f"unique-p{saturation['prompt_tokens']}-s{splits}"
            report_path = self.output / "raw" / "matrix-tuning" / f"{key}.json"
            stdout_path = self.output / "raw" / "matrix-tuning" / f"{key}.stdout"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.checkpoint_done("matrix-tuning", "ultravec", key):
                command = [
                    str(python), str(ROOT / "integrations/vllm/bench_decode.py"),
                    "--mode", "tensor_twopass_n8",
                    "--tokens", str(saturation["prompt_tokens"]),
                    "--batches", ",".join(str(value) for value in batches),
                    "--splits", str(splits), "--cache-layout", "unique",
                    "--repetitions", "30", "--warmups", "10",
                    "--seed", str(self.config["seeds"][0]),
                    "--output", str(report_path),
                ]
                tuning_environment = self.environment.copy()
                tuning_environment["ULTRAVEC_KV_PROFILE_SPLITS"] = str(splits)
                completed = subprocess.run(
                    command, cwd=ROOT, env=tuning_environment,
                    text=True, capture_output=True,
                )
                stdout_path.write_text(
                    completed.stdout + completed.stderr, encoding="utf-8"
                )
                if completed.returncode:
                    raise RuntimeError(
                        f"unique split fallback S{splits} failed: {stdout_path}"
                    )
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if len(report["rows"]) != len(batches) or not all(
                    row["candidate_vs_scalar_within_rtol_0_02_atol_0_002"]
                    for row in report["rows"]
                ):
                    raise RuntimeError(f"unique split fallback invalid: {key}")
                self.save_checkpoint(
                    "matrix-tuning", "ultravec", key,
                    {
                        "status": "pass", "splits": splits,
                        "command": command,
                        "report": str(report_path.relative_to(self.output)),
                        "report_sha256": sha256_file(report_path),
                        "stdout": str(stdout_path.relative_to(self.output)),
                        "stdout_sha256": sha256_file(stdout_path),
                    },
                )
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
        best = []
        for batch in batches:
            candidates = [
                {
                    "splits": report["splits_override"],
                    **next(
                        row for row in report["rows"]
                        if row["batch_size"] == batch
                    ),
                }
                for report in reports
            ]
            winner = max(
                candidates, key=lambda row: row["compressed_over_bf16_speed"]
            )
            best.append(
                {
                    "batch_size": batch, "best_splits": winner["splits"],
                    "compressed_over_bf16_speed": winner["compressed_over_bf16_speed"],
                    "compressed_median_microseconds": winner["compressed_median_microseconds"],
                    "bf16_fa2_median_microseconds": winner["bf16_fa2_median_microseconds"],
                }
            )
        return {
            "status": "diagnostic-after-native-unique-c16-miss",
            "mode": "tensor_twopass_n8", "tokens": saturation["prompt_tokens"],
            "splits": self.config["matrix"]["split_fallback"],
            "batches": batches, "best_by_batch": best,
        }

    def checkpoints(self, phase: str, backend: str) -> list[dict[str, Any]]:
        directory = self.output / "checkpoints" / phase / backend
        if not directory.is_dir():
            return []
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(directory.glob("*.json"))
        ]

    @staticmethod
    def _group_key(row: dict[str, Any]) -> tuple[object, ...]:
        point = row["point"]
        return (
            point["family"], point["layout"], point["prompt_tokens"],
            point["output_tokens"], point["concurrency"],
        )

    def summarize_matrix(self) -> dict[str, Any]:
        grouped: dict[tuple[object, ...], dict[str, list[dict[str, Any]]]] = {}
        for backend in self.config["backends"]:
            for row in self.checkpoints("matrix", backend):
                grouped.setdefault(self._group_key(row), {}).setdefault(backend, []).append(row)
        pairs = []
        for key, backends in sorted(grouped.items(), key=lambda item: str(item[0])):
            if set(backends) != set(self.config["backends"]):
                continue
            baseline = backends["bf16"]
            candidate = backends["ultravec"]
            bf16_throughput = statistics.mean(
                row["metrics"]["output_throughput"] for row in baseline
            )
            uv_throughput = statistics.mean(
                row["metrics"]["output_throughput"] for row in candidate
            )
            bf16_energy = sum(
                row["nvml"]["energy_joules"] for row in baseline
                if row["nvml"]["energy_joules"] is not None
            )
            uv_energy = sum(
                row["nvml"]["energy_joules"] for row in candidate
                if row["nvml"]["energy_joules"] is not None
            )
            pairs.append(
                {
                    "family": key[0], "layout": key[1],
                    "prompt_tokens": key[2], "output_tokens": key[3],
                    "concurrency": key[4], "repetitions": len(baseline),
                    "bf16_output_tokens_per_second": bf16_throughput,
                    "ultravec_output_tokens_per_second": uv_throughput,
                    "throughput_ratio": uv_throughput / bf16_throughput,
                    "bf16_energy_joules": bf16_energy or None,
                    "ultravec_energy_joules": uv_energy or None,
                    "energy_ratio": (
                        uv_energy / bf16_energy if bf16_energy and uv_energy else None
                    ),
                }
            )
        gates = self.config["gates"]
        shared_rows = [row for row in pairs if row["layout"] == "shared"]
        unique_c16 = [
            row for row in pairs
            if row["family"].endswith("unique-saturation")
            and row["concurrency"] == 16
        ]
        gate_results = {
            "shared_c8": all(
                row["throughput_ratio"] >= gates["shared_throughput_ratio_c8"]
                for row in shared_rows if row["concurrency"] == 8
            ) and any(row["concurrency"] == 8 for row in shared_rows),
            "shared_c16": all(
                row["throughput_ratio"] >= gates["shared_throughput_ratio_c16"]
                for row in shared_rows if row["concurrency"] == 16
            ) and any(row["concurrency"] == 16 for row in shared_rows),
            "one_new_shared_crossover": any(
                row["throughput_ratio"] >= gates["one_new_point_throughput_ratio"]
                for row in shared_rows
            ),
            "shared_energy": all(
                row["energy_ratio"] is not None
                and row["energy_ratio"] <= gates["energy_ratio"]
                for row in shared_rows
            ) if shared_rows else False,
            "unique_c16": len(unique_c16) == 1 and unique_c16[0]["throughput_ratio"] >= gates["unique_c16_throughput_ratio"],
        }
        capacities: dict[str, int] = {}
        for backend in self.config["backends"]:
            summaries = (self.output / "servers" / "matrix").glob(
                f"*/{backend}/summary.json"
            )
            values = [
                json.loads(path.read_text(encoding="utf-8")).get(
                    "kv_cache_capacity_tokens"
                )
                for path in summaries
            ]
            present = [int(value) for value in values if value is not None]
            if present:
                capacities[backend] = max(present)
        capacity_ratio = (
            capacities.get("ultravec", 0) / capacities["bf16"]
            if capacities.get("bf16") else None
        )
        gate_results["capacity"] = (
            capacity_ratio is not None and capacity_ratio >= gates["capacity_ratio"]
        )
        return {
            "schema_version": 1,
            "status": "complete",
            "identity": self.identity,
            "pairs": pairs,
            "capacity_tokens": capacities,
            "capacity_ratio": capacity_ratio,
            "gates": gate_results,
            "gates_pass": all(gate_results.values()),
        }

    def corpus_token_windows(
        self, model_name: str
    ) -> tuple[list[list[int]], dict[str, Any]]:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from datasets import Dataset, config as datasets_config, load_dataset
        from transformers import AutoTokenizer

        quality = self.config["quality"]
        model = self.config["models"][model_name]
        tokenizer = AutoTokenizer.from_pretrained(
            model_source(model), local_files_only=True
        )
        cached_arrow = (
            Path(datasets_config.HF_DATASETS_CACHE)
            / "wikitext/wikitext-2-raw-v1/0.0.0"
            / quality["dataset_revision"]
            / "wikitext-test.arrow"
        )
        if cached_arrow.is_file():
            dataset = Dataset.from_file(str(cached_arrow))
        else:
            dataset = load_dataset(
                quality["dataset"], quality["dataset_config"],
                split=quality["dataset_split"],
                revision=quality["dataset_revision"],
                download_mode="reuse_dataset_if_exists",
            )
        corpus = "\n\n".join(dataset["text"])
        token_ids = tokenizer(corpus, add_special_tokens=False).input_ids
        count = int(model["quality_windows"])
        tokens = int(model["quality_tokens"])
        required = count * tokens
        if len(token_ids) < required:
            raise RuntimeError(
                f"Wikitext provides {len(token_ids)} tokens, need {required} "
                f"for {model_name}"
            )
        windows = [
            token_ids[index * tokens:(index + 1) * tokens]
            for index in range(count)
        ]
        return windows, {
            "dataset": (
                f"{quality['dataset']}:{quality['dataset_config']}:"
                f"{quality['dataset_split']}"
            ),
            "dataset_revision": quality["dataset_revision"],
            "corpus_characters": len(corpus),
            "corpus_tokens": len(token_ids),
            "window_tokens": tokens,
            "windows": count,
        }

    @staticmethod
    def target_prompt_logprobs(
        prompt_ids: list[int], rows: list[dict[str, Any] | None]
    ) -> list[float]:
        if len(rows) != len(prompt_ids):
            raise RuntimeError(
                f"prompt logprob length mismatch: {len(rows)} != {len(prompt_ids)}"
            )
        output = []
        for index in range(1, len(prompt_ids)):
            row = rows[index]
            if row is None:
                raise RuntimeError(f"missing prompt logprob at token {index}")
            entry = row.get(str(prompt_ids[index]))
            if entry is None:
                entry = row.get(prompt_ids[index])  # type: ignore[arg-type]
            if entry is None:
                raise RuntimeError(
                    f"target token {prompt_ids[index]} absent from prompt logprobs "
                    f"at position {index}"
                )
            value = entry["logprob"] if isinstance(entry, dict) else entry
            output.append(float(value))
        return output

    @staticmethod
    def generated_top_logprobs(choice: dict[str, Any]) -> list[dict[str, float]]:
        logprobs = choice.get("logprobs")
        if not logprobs:
            raise RuntimeError("completion did not return generated logprobs")
        return [
            {} if row is None else {str(token): float(value) for token, value in row.items()}
            for row in logprobs["top_logprobs"]
        ]

    def run_quality(self) -> None:
        quality = self.config["quality"]
        if self.dry_run:
            for model_name in quality["models"]:
                model = self.config["models"][model_name]
                for backend in self.config["backends"]:
                    for window in range(model["quality_windows"]):
                        print(f"quality/{backend}/{model_name}-w{window:02d}")
                    if model_name == "qwen7" and quality["task_probes"]:
                        print(f"quality/{backend}/{model_name}-task-probes")
            return
        total = sum(
            self.config["models"][name]["quality_windows"]
            for name in quality["models"]
        ) * len(self.config["backends"])
        self.update_manifest("quality", "running", points=total)
        try:
            for model_name in quality["models"]:
                windows, corpus = self.corpus_token_windows(model_name)
                atomic_json(self.output / f"quality-corpus-{model_name}.json", corpus)
                model = self.config["models"][model_name]
                for backend in self.config["backends"]:
                    keys = [f"{model_name}-w{index:02d}" for index in range(len(windows))]
                    tasks_key = f"{model_name}-task-probes"
                    needs_tasks = (
                        model_name == "qwen7" and quality["task_probes"]
                        and not self.checkpoint_done("quality", backend, tasks_key)
                    )
                    if all(
                        self.checkpoint_done("quality", backend, key) for key in keys
                    ) and not needs_tasks:
                        continue
                    with self.server("quality", backend, model_name) as log_path:
                        for window_index, prompt_ids in enumerate(windows):
                            key = keys[window_index]
                            if self.checkpoint_done("quality", backend, key):
                                continue
                            self.reset_prefix_cache()
                            scoring_payload: dict[str, object] = {
                                "model": model["id"], "prompt": prompt_ids,
                                "add_special_tokens": False, "temperature": 0,
                                "max_tokens": 1,
                                "ignore_eos": True, "seed": self.config["seeds"][0],
                                "prompt_logprobs": quality["prompt_logprobs"],
                                "return_token_ids": True,
                            }
                            started = time.perf_counter()
                            scoring_response = fetch_json(
                                f"{self.base_url}/v1/completions",
                                payload=scoring_payload,
                                timeout=self.config["runtime"]["startup_timeout_seconds"],
                            )
                            scoring_choice = scoring_response["choices"][0]
                            returned_prompt = scoring_choice.get("prompt_token_ids")
                            if returned_prompt != prompt_ids:
                                raise RuntimeError(
                                    f"server changed quality prompt tokens for {key}"
                                )
                            target = self.target_prompt_logprobs(
                                prompt_ids, scoring_choice["prompt_logprobs"]
                            )
                            decode_prompt = (
                                prompt_ids[:-quality["decode_tokens"]]
                                if model_name == "mistral7" else prompt_ids
                            )
                            decode_response = fetch_json(
                                f"{self.base_url}/v1/completions",
                                payload={
                                    "model": model["id"], "prompt": decode_prompt,
                                    "add_special_tokens": False, "temperature": 0,
                                    "max_tokens": quality["decode_tokens"],
                                    "ignore_eos": True,
                                    "seed": self.config["seeds"][0],
                                    "logprobs": quality["prompt_logprobs"],
                                    "return_tokens_as_token_ids": True,
                                    "return_token_ids": True,
                                },
                                timeout=self.config["runtime"]["startup_timeout_seconds"],
                            )
                            elapsed = time.perf_counter() - started
                            decode_choice = decode_response["choices"][0]
                            generated_ids = [
                                int(value) for value in decode_choice["token_ids"]
                            ]
                            if len(generated_ids) != quality["decode_tokens"]:
                                raise RuntimeError(
                                    f"short deterministic decode for {key}: "
                                    f"{len(generated_ids)}"
                                )
                            raw_path = (
                                self.output / "raw" / "quality" / backend
                                / f"{key}.json.gz"
                            )
                            atomic_gzip_json(
                                raw_path,
                                {
                                    "scoring_response": scoring_response,
                                    "decode_response": decode_response,
                                },
                            )
                            self.save_checkpoint(
                                "quality", backend, key,
                                {
                                    "status": "pass", "backend": backend,
                                    "model": model_name, "window": window_index,
                                    "prompt_tokens": len(prompt_ids),
                                    "target_logprobs": target,
                                    "mean_nll": -statistics.mean(target),
                                    "decode_prompt_tokens": len(decode_prompt),
                                    "generated_token_ids": generated_ids,
                                    "generated_top_logprobs": self.generated_top_logprobs(
                                        decode_choice
                                    ),
                                    "scoring_usage": scoring_response.get("usage"),
                                    "decode_usage": decode_response.get("usage"),
                                    "wall_seconds": elapsed,
                                    "raw_result": str(raw_path.relative_to(self.output)),
                                    "raw_result_sha256": sha256_file(raw_path),
                                    "server_log": str(log_path.relative_to(self.output)),
                                },
                            )
                        if needs_tasks:
                            rows = []
                            for case, item in enumerate(quality_prompts()):
                                response = fetch_json(
                                    f"{self.base_url}/v1/completions",
                                    payload={
                                        "model": model["id"],
                                        "prompt": item["prompt"],
                                        "temperature": 0, "max_tokens": 128,
                                        "seed": self.config["seeds"][0],
                                    },
                                )
                                text = response["choices"][0]["text"]
                                rows.append(
                                    {
                                        "case": case, "expected": item["expected"],
                                        "expected_found": item["expected"].casefold() in text.casefold(),
                                        "text": text, "usage": response.get("usage"),
                                    }
                                )
                            self.save_checkpoint(
                                "quality", backend, tasks_key,
                                {
                                    "status": "pass", "backend": backend,
                                    "model": model_name, "task_probes": rows,
                                    "expected_passes": sum(
                                        row["expected_found"] for row in rows
                                    ),
                                    "server_log": str(log_path.relative_to(self.output)),
                                },
                            )
            summary = self.summarize_quality()
            atomic_json(self.output / "quality-summary.json", summary)
            self.update_manifest(
                "quality", "pass", summary="quality-summary.json",
                gates_pass=summary["gates_pass"],
            )
        except Exception as failure:
            self.update_manifest("quality", "failed", failure=repr(failure))
            raise

    def summarize_quality(self) -> dict[str, Any]:
        gates = self.config["gates"]
        model_rows = []
        gate_results: dict[str, bool] = {}
        for model_name in self.config["quality"]["models"]:
            by_backend: dict[str, dict[int, dict[str, Any]]] = {}
            for backend in self.config["backends"]:
                by_backend[backend] = {
                    int(row["window"]): row
                    for row in self.checkpoints("quality", backend)
                    if row.get("model") == model_name and "window" in row
                }
            common = sorted(set(by_backend["bf16"]) & set(by_backend["ultravec"]))
            if len(common) != self.config["models"][model_name]["quality_windows"]:
                raise RuntimeError(f"quality windows incomplete for {model_name}")
            baseline_logprobs: list[float] = []
            candidate_logprobs: list[float] = []
            comparisons = 0
            agreements = 0
            top20_jaccard = []
            first_divergences = []
            for window in common:
                baseline = by_backend["bf16"][window]
                candidate = by_backend["ultravec"][window]
                baseline_logprobs.extend(baseline["target_logprobs"])
                candidate_logprobs.extend(candidate["target_logprobs"])
                divergence = None
                for index, (left, right) in enumerate(zip(
                    baseline["generated_token_ids"], candidate["generated_token_ids"]
                )):
                    comparisons += 1
                    if left != right:
                        divergence = index
                        break
                    agreements += 1
                    left_top = set(baseline["generated_top_logprobs"][index])
                    right_top = set(candidate["generated_top_logprobs"][index])
                    top20_jaccard.append(
                        len(left_top & right_top) / len(left_top | right_top)
                        if left_top | right_top else 1.0
                    )
                first_divergences.append(divergence)
            deltas = [
                candidate - baseline
                for baseline, candidate in zip(
                    baseline_logprobs, candidate_logprobs
                )
            ]
            bf16_nll = -statistics.mean(baseline_logprobs)
            uv_nll = -statistics.mean(candidate_logprobs)
            row = {
                "model": model_name, "windows": len(common),
                "scored_tokens": len(deltas), "bf16_mean_nll": bf16_nll,
                "ultravec_mean_nll": uv_nll, "mean_nll_delta": uv_nll - bf16_nll,
                "bf16_perplexity": math.exp(bf16_nll),
                "ultravec_perplexity": math.exp(uv_nll),
                "perplexity_ratio": math.exp(uv_nll - bf16_nll),
                "p99_abs_target_logprob_delta": percentile(
                    (abs(value) for value in deltas), 0.99
                ),
                "matched_history_top1_comparisons": comparisons,
                "matched_history_top1_agreements": agreements,
                "decode_top1_agreement": agreements / comparisons,
                "mean_matched_history_top20_jaccard": (
                    statistics.mean(top20_jaccard) if top20_jaccard else None
                ),
                "first_divergence_token_by_window": first_divergences,
            }
            model_rows.append(row)
            gate_results[f"{model_name}_perplexity"] = (
                row["perplexity_ratio"] <= gates["quality_perplexity_ratio"]
            )
            gate_results[f"{model_name}_nll"] = (
                row["mean_nll_delta"] <= gates["quality_mean_nll_delta"]
            )
            gate_results[f"{model_name}_decode"] = (
                row["decode_top1_agreement"] >= gates["quality_decode_top1_agreement"]
            )
            gate_results[f"{model_name}_target_logprob"] = (
                row["p99_abs_target_logprob_delta"]
                <= gates["quality_p99_abs_target_logprob_delta"]
            )
        task_rows = {}
        for backend in self.config["backends"]:
            matches = [
                row for row in self.checkpoints("quality", backend)
                if row.get("model") == "qwen7" and "task_probes" in row
            ]
            if len(matches) != 1:
                raise RuntimeError(f"Qwen task probes incomplete for {backend}")
            task_rows[backend] = matches[0]
        task_pairs = []
        for baseline, candidate in zip(
            task_rows["bf16"]["task_probes"],
            task_rows["ultravec"]["task_probes"],
        ):
            task_pairs.append(
                {
                    "case": baseline["case"],
                    "exact_text": baseline["text"] == candidate["text"],
                    "bf16_expected_found": baseline["expected_found"],
                    "ultravec_expected_found": candidate["expected_found"],
                }
            )
        gate_results["qwen_task_expected"] = (
            task_rows["ultravec"]["expected_passes"]
            == gates["qwen_task_expected_passes"]
        )
        return {
            "schema_version": 1, "status": "complete",
            "identity": self.identity, "models": model_rows,
            "qwen_task": {
                "bf16_expected_passes": task_rows["bf16"]["expected_passes"],
                "ultravec_expected_passes": task_rows["ultravec"]["expected_passes"],
                "exact_text_matches": sum(row["exact_text"] for row in task_pairs),
                "pairs": task_pairs,
            },
            "gates": gate_results, "gates_pass": all(gate_results.values()),
        }

    def prompt_pool(
        self,
        model_name: str,
        layout: str,
        prompt_tokens: int,
        count: int,
        suffix_tokens: int,
        seed: int,
    ) -> tuple[list[list[int]], int]:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from transformers import AutoTokenizer

        model = self.config["models"][model_name]
        tokenizer = AutoTokenizer.from_pretrained(
            model_source(model), local_files_only=True
        )
        special = set(tokenizer.all_special_ids)
        vocabulary = sorted(set(tokenizer.get_vocab().values()) - special)
        if not vocabulary:
            raise RuntimeError("tokenizer has no non-special vocabulary")
        rng = random.Random(seed)

        def tokens(length: int) -> list[int]:
            return [vocabulary[rng.randrange(len(vocabulary))] for _ in range(length)]

        if layout == "shared":
            if not 0 < suffix_tokens < prompt_tokens:
                raise ValueError("shared prompt pool requires a bounded suffix")
            prefix = tokens(prompt_tokens - suffix_tokens)
            return [prefix + tokens(suffix_tokens) for _ in range(count)], len(tokenizer)
        if layout != "unique":
            raise ValueError(f"unknown prompt layout: {layout}")
        return [tokens(prompt_tokens) for _ in range(count)], len(tokenizer)

    async def stream_soak(
        self,
        model_id: str,
        prompts: list[list[int]],
        output_tokens: int,
        concurrency: int,
        duration_seconds: int,
        seed: int,
        repeat_mutation_begin: int,
        tokenizer_size: int,
    ) -> list[dict[str, Any]]:
        import aiohttp

        deadline = time.monotonic() + duration_seconds
        next_request = 0
        rows: list[dict[str, Any]] = []
        timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_read=900)

        async def worker(worker_id: int, session: aiohttp.ClientSession) -> None:
            nonlocal next_request
            while time.monotonic() < deadline:
                request_index = next_request
                next_request += 1
                prompt_ids = prompts[request_index % len(prompts)]
                cycle = request_index // len(prompts)
                # Never turn a finite client prompt pool into accidental
                # full-prompt cache hits. Mutating one token per physical page
                # preserves the intended shared prefix and makes all private
                # pages distinct on every later cycle.
                prompt_ids = repeated_prompt_variant(
                    prompt_ids, cycle, repeat_mutation_begin, tokenizer_size
                )
                started = time.monotonic()
                token_times: list[float] = []
                generated = 0
                failure = None
                usage = None
                try:
                    async with session.post(
                        f"{self.base_url}/v1/completions",
                        json={
                            "model": model_id, "prompt": prompt_ids,
                            "add_special_tokens": False, "temperature": 0,
                            "max_tokens": output_tokens, "ignore_eos": True,
                            "seed": seed + request_index,
                            "stream": True, "stream_options": {"include_usage": True},
                            "return_token_ids": True,
                        },
                    ) as response:
                        if response.status != 200:
                            raise RuntimeError(
                                f"HTTP {response.status}: {await response.text()}"
                            )
                        async for raw_line in response.content:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data: "):
                                continue
                            payload = line[6:]
                            if payload == "[DONE]":
                                break
                            event = json.loads(payload)
                            if event.get("usage"):
                                usage = event["usage"]
                            choices = event.get("choices", [])
                            if not choices:
                                continue
                            ids = choices[0].get("token_ids") or []
                            now = time.monotonic()
                            generated += len(ids)
                            token_times.extend([now] * len(ids))
                except Exception as exception:
                    failure = f"{type(exception).__name__}: {exception}"
                finished = time.monotonic()
                rows.append(
                    {
                        "request": request_index, "worker": worker_id,
                        "started_monotonic": started,
                        "finished_monotonic": finished,
                        "request_latency_seconds": finished - started,
                        "ttft_seconds": (
                            token_times[0] - started if token_times else None
                        ),
                        "itl_seconds": [
                            right - left for left, right in zip(token_times, token_times[1:])
                        ],
                        "generated_tokens": generated,
                        "short_response": generated != output_tokens,
                        "failure": failure, "usage": usage,
                    }
                )

        async with aiohttp.ClientSession(
            timeout=timeout, read_bufsize=SOAK_STREAM_READ_BUFSIZE
        ) as session:
            await asyncio.gather(
                *(worker(worker_id, session) for worker_id in range(concurrency))
            )
        return sorted(rows, key=lambda row: row["request"])

    def summarize_soak_rows(
        self,
        rows: list[dict[str, Any]],
        nvml: dict[str, Any],
        started: float,
        window_seconds: int,
    ) -> dict[str, Any]:
        successful = [row for row in rows if row["failure"] is None]
        failed = len(rows) - len(successful)
        short = sum(row["short_response"] for row in successful)
        ttfts = [row["ttft_seconds"] for row in successful if row["ttft_seconds"] is not None]
        latencies = [row["request_latency_seconds"] for row in successful]
        itls = [value for row in successful for value in row["itl_seconds"]]
        buckets: dict[int, int] = {}
        for row in successful:
            bucket = int((row["finished_monotonic"] - started) // window_seconds)
            buckets[bucket] = buckets.get(bucket, 0) + row["generated_tokens"]
        throughput_windows = [
            {
                "window": bucket,
                "output_tokens": buckets.get(bucket, 0),
                "output_tokens_per_second": buckets.get(bucket, 0) / window_seconds,
            }
            for bucket in range(max(buckets, default=-1) + 1)
        ]
        complete_windows = throughput_windows[:-1] if len(throughput_windows) > 1 else throughput_windows
        throughput_decline = None
        if len(complete_windows) >= 2 and complete_windows[0]["output_tokens_per_second"]:
            throughput_decline = max(
                0.0,
                1.0 - complete_windows[-1]["output_tokens_per_second"]
                / complete_windows[0]["output_tokens_per_second"],
            )
        telemetry = nvml["samples"]
        warm = [
            row for row in telemetry
            if row["monotonic_seconds"] - started >= window_seconds
        ]
        memory_growth = None
        if warm:
            memory_growth = max(row["memory_used_mib"] for row in warm) - warm[0]["memory_used_mib"]
        total_tokens = sum(row["generated_tokens"] for row in successful)
        energy = nvml["energy_joules"]
        return {
            "requests": len(rows), "completed_requests": len(successful),
            "failed_requests": failed, "short_responses": short,
            "output_tokens": total_tokens,
            "mean_ttft_seconds": statistics.mean(ttfts) if ttfts else None,
            "p99_ttft_seconds": percentile(ttfts, 0.99),
            "mean_itl_seconds": statistics.mean(itls) if itls else None,
            "p99_itl_seconds": percentile(itls, 0.99),
            "mean_request_latency_seconds": statistics.mean(latencies) if latencies else None,
            "p99_request_latency_seconds": percentile(latencies, 0.99),
            "throughput_windows": throughput_windows,
            "throughput_decline_fraction": throughput_decline,
            "memory_growth_after_warmup_mib": memory_growth,
            "energy_joules": energy,
            "joules_per_output_token": energy / total_tokens if energy and total_tokens else None,
            "peak_memory_used_mib": max(
                (row["memory_used_mib"] for row in telemetry), default=None
            ),
            "peak_power_watts": max(
                (row["power_watts"] for row in telemetry), default=None
            ),
            "peak_temperature_c": max(
                (row["temperature_c"] for row in telemetry), default=None
            ),
        }

    def run_soak(self) -> None:
        soak = self.config["soak"]
        duration = self.soak_seconds_override or int(soak["duration_seconds"])
        if self.dry_run:
            for backend in self.config["backends"]:
                for layout in soak["layouts"]:
                    print(f"soak/{backend}/{soak['model']}-{layout}-{duration}s")
            return
        self.update_manifest("soak", "running", duration_seconds_per_cell=duration)
        try:
            model_name = soak["model"]
            model = self.config["models"][model_name]
            for backend in self.config["backends"]:
                pending = [
                    layout for layout in soak["layouts"]
                    if not self.checkpoint_done(
                        "soak", backend, f"{model_name}-{layout}-{duration}s"
                    )
                ]
                if not pending:
                    continue
                with self.server("soak", backend, model_name) as log_path:
                    for layout in pending:
                        key = f"{model_name}-{layout}-{duration}s"
                        self.reset_prefix_cache()
                        prompts, tokenizer_size = self.prompt_pool(
                            model_name, layout, soak["prompt_tokens"],
                            max(32, 2 * soak["concurrency"]),
                            soak["shared_suffix_tokens"], self.config["seeds"][0],
                        )
                        sampler = NvmlSampler(soak["telemetry_interval_seconds"])
                        sampler.start()
                        started = time.monotonic()
                        rows = asyncio.run(
                            self.stream_soak(
                                model["id"], prompts, soak["output_tokens"],
                                soak["concurrency"], duration,
                                self.config["seeds"][0],
                                (
                                    soak["prompt_tokens"] - soak["shared_suffix_tokens"]
                                    if layout == "shared" else 0
                                ),
                                tokenizer_size,
                            )
                        )
                        sampler.stop()
                        raw_path = self.output / "raw" / "soak" / backend / f"{key}.json.gz"
                        nvml = sampler.report()
                        atomic_gzip_json(raw_path, {"requests": rows, "nvml": nvml})
                        summary = self.summarize_soak_rows(
                            rows, nvml, started, soak["window_seconds"]
                        )
                        gates = self.config["gates"]
                        gate_results = {
                            "zero_failed_requests": summary["failed_requests"]
                            == gates["soak_failed_requests"],
                            "zero_short_responses": summary["short_responses"]
                            == gates["soak_short_responses"],
                            "memory_growth": (
                                summary["memory_growth_after_warmup_mib"] is not None
                                and summary["memory_growth_after_warmup_mib"]
                                <= gates["soak_memory_growth_mib"]
                            ),
                            "throughput_stability": (
                                summary["throughput_decline_fraction"] is not None
                                and summary["throughput_decline_fraction"]
                                <= gates["soak_throughput_decline_fraction"]
                            ),
                        }
                        if ERROR_PATTERNS.search(
                            log_path.read_text(encoding="utf-8", errors="replace")
                        ):
                            gate_results["server_log_clean"] = False
                        else:
                            gate_results["server_log_clean"] = True
                        self.save_checkpoint(
                            "soak", backend, key,
                            {
                                "status": "pass", "backend": backend,
                                "model": model_name, "layout": layout,
                                "duration_seconds": duration,
                                "workload": {
                                    "prompt_tokens": soak["prompt_tokens"],
                                    "output_tokens": soak["output_tokens"],
                                    "concurrency": soak["concurrency"],
                                    "prompt_pool": len(prompts),
                                },
                                "summary": summary, "gates": gate_results,
                                "gates_pass": all(gate_results.values()),
                                "raw_result": str(raw_path.relative_to(self.output)),
                                "raw_result_sha256": sha256_file(raw_path),
                                "server_log": str(log_path.relative_to(self.output)),
                            },
                        )
            summary = self.summarize_soaks(duration)
            atomic_json(self.output / "soak-summary.json", summary)
            self.update_manifest(
                "soak", "pass", summary="soak-summary.json",
                gates_pass=summary["gates_pass"],
            )
        except Exception as failure:
            self.update_manifest("soak", "failed", failure=repr(failure))
            raise

    def summarize_soaks(self, duration: int) -> dict[str, Any]:
        rows = []
        for backend in self.config["backends"]:
            rows.extend(self.checkpoints("soak", backend))
        expected = len(self.config["backends"]) * len(self.config["soak"]["layouts"])
        if len(rows) != expected:
            raise RuntimeError(f"soak cells incomplete: {len(rows)} != {expected}")
        return {
            "schema_version": 1, "status": "complete",
            "identity": self.identity, "duration_seconds_per_cell": duration,
            "cells": [
                {
                    key: row[key] for key in (
                        "backend", "layout", "duration_seconds", "summary",
                        "gates", "gates_pass",
                    )
                }
                for row in rows
            ],
            "gates_pass": all(row["gates_pass"] for row in rows),
        }

    @staticmethod
    def sanitizer_clean(tool: str, output: str) -> bool:
        if tool == "racecheck":
            return "RACECHECK SUMMARY: 0 hazards" in output
        return "ERROR SUMMARY: 0 errors" in output

    def run_sanitizers(self) -> None:
        config = self.config["sanitizers"]
        cases = config["scalar_branches"]
        if self.dry_run:
            for case in cases:
                tools = ["memcheck"] if case["name"].startswith("production-") else config["tools"]
                for tool in tools:
                    print(f"sanitizers/{tool}/{case['name']}")
            return
        self.update_manifest("sanitizers", "running")
        try:
            sanitizer = Path("/usr/local/cuda-12.8/bin/compute-sanitizer")
            if not sanitizer.is_file():
                raise RuntimeError(f"compute-sanitizer missing: {sanitizer}")
            python = Path(self.config["runtime"]["venv"]) / "bin/python"
            for case in cases:
                tools = (
                    ["memcheck"]
                    if case["name"].startswith("production-")
                    else config["tools"]
                )
                layout = "unique" if case["prefix_tokens"] == 0 else "shared"
                for tool in tools:
                    key = f"{tool}-{case['name']}"
                    if self.checkpoint_done("sanitizers", "cuda", key):
                        continue
                    report_path = self.output / "raw" / "sanitizers" / f"{key}.json"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    if "attention_mode" in case:
                        split = int(case["splits"])
                        suffix = "" if split == 16 else f"_s{split}"
                        selected = ULTRAVEC_LAYOUTS[self.ultravec_layout]
                        module = (
                            ROOT / "kernels/build"
                            / f"{selected['ptx_stem']}{suffix}_sm_120.ptx"
                        )
                        probe = [
                            str(python),
                            str(ROOT / "kernels/probe_k8v4_d128.py"),
                            "--tokens", str(case["tokens"]),
                            "--batch", str(case["batch"]),
                            "--splits", str(split),
                            "--attention-mode", str(case["attention_mode"]),
                            "--iterations", "1",
                            "--module", str(module),
                            "--value-group-size",
                            str(selected["value_group_size"]),
                            "--transform", str(selected["transform"]),
                            "--seed", str(self.config["seeds"][0]),
                            "--output", str(report_path),
                        ]
                    else:
                        probe = [
                            str(python),
                            str(ROOT / "integrations/vllm/bench_decode.py"),
                            "--mode", "tensor_twopass_dynamic",
                            "--tokens", str(case["tokens"]),
                            "--batches", str(case["batch"]),
                            "--splits", str(case["splits"]),
                            "--cache-layout", layout,
                            "--shared-prefix-tokens", str(case["prefix_tokens"]),
                            "--repetitions", "1", "--warmups", "0",
                            "--seed", str(self.config["seeds"][0]),
                            "--output", str(report_path),
                        ]
                        if not case["name"].startswith("production-"):
                            probe.append("--device-prefix-override")
                            if layout == "shared":
                                probe.append("--graph-branch-flip")
                        if tool == "initcheck":
                            probe.append("--skip-bf16-graph")
                    command = [
                        str(sanitizer), "--tool", tool,
                        "--error-exitcode", "97", *probe,
                    ]
                    sanitizer_environment = self.environment.copy()
                    sanitizer_environment["ULTRAVEC_KV_PROFILE_SPLITS"] = ",".join(
                        str(value) for value in sorted({4, 8, case["splits"]})
                    )
                    completed = subprocess.run(
                        command, cwd=ROOT, env=sanitizer_environment,
                        text=True, capture_output=True,
                    )
                    log_path = self.output / "raw" / "sanitizers" / f"{key}.log"
                    log_path.write_text(
                        completed.stdout + completed.stderr, encoding="utf-8"
                    )
                    combined = completed.stdout + completed.stderr
                    if completed.returncode or not self.sanitizer_clean(tool, combined):
                        raise RuntimeError(
                            f"sanitizer {key} failed with {completed.returncode}: {log_path}"
                        )
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    if "attention_mode" in case:
                        if not (
                            report["byte_mismatches"] == 0
                            and report["materialize_max_abs"] == 0
                            and report["within_rtol_0_02_atol_0_002"]
                            and report["cuda_graph_bit_stable"]
                        ):
                            raise RuntimeError(
                                f"scalar oracle or graph gate failed: {key}"
                            )
                    else:
                        rows = report["rows"]
                        if not rows or not all(
                            row[
                                "candidate_vs_scalar_within_rtol_0_02_atol_0_002"
                            ]
                            and row["compressed_graph_replay_identical"]
                            for row in rows
                        ):
                            raise RuntimeError(
                                f"numerical or graph gate failed: {key}"
                            )
                        if (
                            layout == "shared"
                            and not case["name"].startswith("production-")
                        ):
                            flip = rows[0]["dynamic_graph_branch_flip"]
                            if not flip or not (
                                flip["unique_within_rtol_0_02_atol_0_002"]
                                and flip["shared_replay_bit_stable_after_unique"]
                            ):
                                raise RuntimeError(
                                    f"dynamic branch flip failed: {key}"
                                )
                    self.save_checkpoint(
                        "sanitizers", "cuda", key,
                        {
                            "status": "pass", "tool": tool, "case": case,
                            "command": command,
                            "report": str(report_path.relative_to(self.output)),
                            "report_sha256": sha256_file(report_path),
                            "log": str(log_path.relative_to(self.output)),
                            "log_sha256": sha256_file(log_path),
                        },
                    )
            rows = self.checkpoints("sanitizers", "cuda")
            expected = sum(
                1 if case["name"].startswith("production-") else len(config["tools"])
                for case in cases
            )
            if len(rows) != expected:
                raise RuntimeError(f"sanitizer cells incomplete: {len(rows)} != {expected}")
            summary = {
                "schema_version": 1, "status": "complete",
                "identity": self.identity, "checks": rows,
                "checks_passed": len(rows), "checks_expected": expected,
                "gates_pass": True,
            }
            atomic_json(self.output / "sanitizer-summary.json", summary)
            self.update_manifest(
                "sanitizers", "pass", summary="sanitizer-summary.json",
                gates_pass=True,
            )
        except Exception as failure:
            self.update_manifest("sanitizers", "failed", failure=repr(failure))
            raise

    def finish(self, requested_phases: list[str]) -> None:
        path = self.output / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        missing = [
            phase for phase in requested_phases
            if manifest["phases"].get(phase, {}).get("status") != "pass"
        ]
        manifest["status"] = "complete" if not missing else "failed"
        manifest["completed_at"] = utc_now()
        manifest["requested_phases"] = requested_phases
        manifest["missing_or_failed_phases"] = missing
        atomic_json(path, manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument(
        "--phase", choices=("matrix", "soak", "quality", "sanitizers", "all"),
        default="all",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--ultravec-layout",
        choices=tuple(ULTRAVEC_LAYOUTS),
        default="g128",
        help="select the uniform versioned UltraVec cache layout",
    )
    parser.add_argument(
        "--soak-seconds-override", type=int,
        help="shortens the soak for test runs; the frozen campaign runs soak.duration_seconds (1800 s)",
    )
    parser.add_argument(
        "--safetensors-load-strategy",
        choices=("lazy", "eager", "prefetch"),
        help=(
            "explicit vLLM checkpoint startup strategy; recorded in the "
            "evidence identity and server command"
        ),
    )
    parser.add_argument(
        "--ultravec-skip-layer",
        action="append",
        default=[],
        metavar="MODEL:LAYER",
        help=(
            "repeatable model-qualified layer retained in native BF16; "
            "for example qwen7:27"
        ),
    )
    args = parser.parse_args()
    if args.soak_seconds_override is not None and args.soak_seconds_override < 1:
        parser.error("soak-seconds-override must be positive")
    try:
        skip_layers = parse_skip_layer_specs(args.ultravec_skip_layer)
    except ValueError as failure:
        parser.error(str(failure))
    output = args.output or ROOT / "results/runs" / (
        "production-validation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    runner = CampaignRunner(
        args.campaign, output, resume=args.resume, dry_run=args.dry_run,
        soak_seconds_override=args.soak_seconds_override,
        skip_layers=skip_layers,
        ultravec_layout=args.ultravec_layout,
        safetensors_load_strategy=args.safetensors_load_strategy,
    )
    runner.prepare()
    phases = (
        ["sanitizers", "quality", "matrix", "soak"]
        if args.phase == "all" else [args.phase]
    )
    actions = {
        "matrix": runner.run_matrix,
        "soak": runner.run_soak,
        "quality": runner.run_quality,
        "sanitizers": runner.run_sanitizers,
    }
    for phase in phases:
        actions[phase]()
    if not args.dry_run:
        runner.finish(phases)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
