#!/usr/bin/env python3
"""Direction-error ladders and Gaussianity statistics on real post-RoPE K/V rows.

Dumps post-RoPE keys, values, the group's first post-RoPE query head and the model's
own causal softmax for a set of (layer, head) cells over the first `--tokens` tokens of
the pinned WikiText-2 test split, then encodes the rows with the trellis key and value
rows (through this artifact's binary and the pinned `ultravec` crate) and the int8/int4
row quantizers V4, G16, rotated G16, V4H, K8 and K8H (re-implemented in numpy) and
reports per-cell direction fidelity, attention-weighted
value error, logit error and attention KL.

Arms
  tv{b}m{M}   trellis value row at b bits and memory M (window-indexed table; the
              state-indexed table at memory M is this codec at memory M-b, so the
              two-bit M=4 / M=6 pair prices the state-indexed convention, kernels/ablation/state_table)
  tk{b}m{M}   trellis key row at b bits and memory M
    v4 v4g16 v4hg16 v4h   per-row int4, group-16 int4, H128 + group-16 int4 (the rotated group-16
                 control), H128 + per-row int4 (V4H's value row)
  k8 k8h         per-row int8, H128 + per-row int8 (the paper's key row)

Metrics per cell:  g = mean cosine(x, x_hat), mse = 2(1-g) on unit rows,
  verr = mean_t ||S_t (V - V_hat)|| / ||S_t V||,  lerr = mean_t ||q_t (K - K_hat)^T|| / ||q_t K^T||,
  akl = mean_t KL(softmax(q_t K^T/sqrt d) || softmax(q_t K_hat^T/sqrt d)).
Gaussianity: after three rounds of seeded random signs and a normalized Walsh-Hadamard
transform of each unit row (the codec's rotation family): kurtosis, DC energy
fraction, largest-coordinate energy share, std/RMS, each averaged over rows.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KV_BIN = Path(os.environ.get("ULTRAVEC_KV_BIN", ROOT / "target/release/ultravec-kv"))
sys.path.insert(0, str(ROOT / "scripts"))
from quality_protocol import DATASET_REVISION, quality_models  # noqa: E402

MODEL_REVISIONS = {m.id: m.revision for m in quality_models().values()}  # configs/models.toml
# (key bits, value bits, memory): one record encode yields a key arm and a value arm
TRELLIS_COMBOS = ((3, 2, 4), (3, 2, 6), (3, 4, 4), (4, 4, 6), (3, 4, 8), (4, 4, 10), (3, 3, 8))


def write_fvecs(path: Path, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype="<f4")
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype="<u4")
    out[:, 0] = d
    out[:, 1:] = arr.view("<u4")
    path.write_bytes(out.tobytes())


def read_fvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u4")
    d = int(raw[0])
    return raw.reshape(-1, d + 1)[:, 1:].view("<f4").copy()


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def pack_bf16_rows(k: np.ndarray, v: np.ndarray) -> bytes:
    return np.concatenate([f32_to_bf16_bits(k), f32_to_bf16_bits(v)], axis=1).astype("<u2").tobytes()


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fp16_round(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


def rtn_rows(x: np.ndarray, limit: int, group: int | None = None) -> np.ndarray:
    n, d = x.shape
    g = d if group is None else group
    xg = x.reshape(n, d // g, g)
    scale = fp16_round(np.abs(xg).max(axis=2, keepdims=True) / limit)
    q = np.where(scale > 0, np.rint(xg / np.where(scale > 0, scale, 1.0)), 0.0)
    return (np.clip(q, -limit, limit) * scale).reshape(n, d)


def hadamard(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32).copy()
    d = y.shape[-1]
    stride = 1
    while stride < d:
        y = y.reshape(-1, d // (2 * stride), 2, stride)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
        y = y.reshape(-1, d)
        stride *= 2
    return y / np.sqrt(d)


def native_recon(kind: str, x: np.ndarray) -> np.ndarray:
    return {
        "v4": lambda: rtn_rows(x, 7),
        "v4g16": lambda: rtn_rows(x, 7, group=16),
        "v4hg16": lambda: hadamard(rtn_rows(hadamard(x), 7, group=16)),
        "v4h": lambda: hadamard(rtn_rows(hadamard(x), 7)),
        "k8": lambda: rtn_rows(x, 127),
        "k8h": lambda: hadamard(rtn_rows(hadamard(x), 127)),
    }[kind]()


def native_bytes(kind: str, d: int) -> int:
    return {"v4": d // 2 + 2, "v4g16": d // 2 + 2 * (d // 16), "v4hg16": d // 2 + 2 * (d // 16), "v4h": d // 2 + 2,
            "k8": d + 2, "k8h": d + 2}[kind]


def trellis_bytes(d: int, bits: int, mem: int, key: bool) -> int:
    return -(-d * bits // 8) + -(-mem // 8) + 2 + (2 if key else 0)


def layout_json(d: int, kb: int, vb: int, mem: int) -> str:
    return json.dumps({
        "format_version": 1, "arithmetic_order": "deterministic_v1", "key_domain": "post_rope",
        "k": {"head_dim": d, "protected_rank": 0, "head_bits": 4,
              "residual": {"dimensions": d, "bits": kb, "memory": mem, "beam_width": 0},
              "row_gain": "fp16", "residual_gain": "fp16"},
        "v": {"head_dim": d, "trellis": {"dimensions": d, "bits": vb, "memory": mem, "beam_width": 0},
              "direction_gain": "fp16"},
        "layers": 1, "kv_heads": 1, "page_tokens": 16, "page_alignment": 128,
    })


def trellis_recon(k: np.ndarray, v: np.ndarray, kb: int, vb: int, mem: int, seed: int, work: Path) -> tuple[np.ndarray, np.ndarray]:
    d = k.shape[1]
    cfg = work / f"layout-k{kb}v{vb}m{mem}.json"
    cfg.write_text(layout_json(d, kb, vb, mem))
    inp, enc, dec = (work / f"{name}-k{kb}v{vb}m{mem}.bin" for name in ("rows", "enc", "dec"))
    inp.write_bytes(pack_bf16_rows(k, v))
    for argv in (
        [str(KV_BIN), "encode-bf16-r0", str(cfg), str(seed), str(seed), str(inp), str(enc)],
        [str(KV_BIN), "decode-f32-r0", str(cfg), str(seed), str(seed), str(enc), str(dec)],
    ):
        r = subprocess.run(argv, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{argv[1]} failed:\n{r.stderr[-2000:]}")
    rows = np.fromfile(dec, dtype="<f4").reshape(-1, 2 * d)
    return rows[:, :d].copy(), rows[:, d:].copy()


def dump(model_id: str, tokens: int, layers: list[int], heads: list[int], out: Path) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import torch
    from datasets import Dataset, config as datasets_config, load_dataset
    from huggingface_hub import constants as hf_constants
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = MODEL_REVISIONS[model_id]
    snapshot = (Path(hf_constants.HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision)
    source = str(snapshot) if snapshot.is_dir() else model_id
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True, local_files_only=True,
    ).cuda().eval()
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_q = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_q)
    grp = n_q // n_kv
    base = float(getattr(cfg, "rope_theta", 10000.0))
    if getattr(cfg, "rope_scaling", None):
        raise SystemExit(f"{model_id}: rope_scaling present; this dump reimplements plain RoPE only")
    cached_arrow = (Path(datasets_config.HF_DATASETS_CACHE) / "wikitext/wikitext-2-raw-v1/0.0.0"
                    / DATASET_REVISION / "wikitext-test.arrow")
    ds = (Dataset.from_file(str(cached_arrow)) if cached_arrow.is_file() else
          load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", revision=DATASET_REVISION))
    text = "\n\n".join(ds["text"])
    ids = tok(text, return_tensors="pt").input_ids[:, :tokens].cuda()
    T = ids.shape[1]
    cap: dict[str, torch.Tensor] = {}

    def hook(name):
        def fn(_m, _i, o):
            cap[name] = o.detach().float().cpu()
        return fn

    handles = [model.model.layers[l].self_attn.q_proj.register_forward_hook(hook(f"q{l}")) for l in layers]
    with torch.no_grad():
        out_ = model(ids, use_cache=True, output_attentions=True)
    for h in handles:
        h.remove()
    pkv, attns = out_.past_key_values, out_.attentions

    def layer_kv(l: int):
        if hasattr(pkv, "layers"):
            return pkv.layers[l].keys[0], pkv.layers[l].values[0]
        return pkv.key_cache[l][0], pkv.value_cache[l][0]

    def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        fr = torch.outer(pos.float(), inv)
        emb = torch.cat((fr, fr), dim=-1)
        half = hd // 2
        rot = torch.cat((-x[:, half:], x[:, :half]), dim=-1)
        return x * emb.cos() + rot * emb.sin()

    out.mkdir(parents=True, exist_ok=True)
    pos = torch.arange(T)
    meta = {"model": model_id, "revision": revision, "dataset_revision": DATASET_REVISION,
            "tokens": T, "head_dim": hd, "n_q": n_q, "n_kv": n_kv, "cells": []}
    for l in layers:
        k_all, v_all = layer_kv(l)
        q_pre = cap[f"q{l}"][0].reshape(T, n_q, hd)
        for h in heads:
            if h >= n_kv:
                continue
            hq = h * grp
            kpost = k_all[h].float().cpu().numpy()
            v = v_all[h].float().cpu().numpy()
            q = rope(q_pre[:, hq, :], pos).numpy()
            s_model = attns[l][0, hq].float().cpu().numpy()
            t = T - 1
            logit = (q[t] @ kpost.T) / np.sqrt(hd)
            s_mine = np.exp(logit - logit.max()); s_mine /= s_mine.sum()
            drift = float(np.abs(s_mine - s_model[t]).max())
            if drift > 2e-2:
                raise RuntimeError(f"L{l}_H{h}: reimplemented RoPE does not reproduce the model's softmax ({drift:.3e})")
            stem = out / f"L{l}_H{h}"
            write_fvecs(stem.with_name(stem.name + "_Kpost.fvecs"), kpost)
            write_fvecs(stem.with_name(stem.name + "_V.fvecs"), v)
            write_fvecs(stem.with_name(stem.name + "_Q.fvecs"), q)
            np.save(stem.with_name(stem.name + "_S.npy"), s_model.astype("float32"))
            meta["cells"].append({"layer": l, "head": h, "q_head": hq, "softmax_drift_last_row": drift})
            print(f"  L{l}_H{h}: T={T} softmax drift {drift:.2e}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    del model
    torch.cuda.empty_cache()
    return meta


def fidelity(x: np.ndarray, xh: np.ndarray) -> tuple[float, float]:
    g = float(np.mean(np.sum(unit_rows(x) * unit_rows(xh), axis=1)))
    return g, 2.0 * (1.0 - g)


def v_error(s: np.ndarray, v: np.ndarray, vh: np.ndarray) -> float:
    ov = s @ v
    den = np.maximum(np.linalg.norm(ov, axis=1), 1e-12)
    return float(np.mean(np.linalg.norm(ov - s @ vh, axis=1) / den))


def k_errors(q: np.ndarray, k: np.ndarray, kh: np.ndarray) -> tuple[float, float]:
    d = k.shape[1]
    lg = (q @ k.T) / np.sqrt(d)
    lh = (q @ kh.T) / np.sqrt(d)
    lerr, akl = [], []
    for t in range(q.shape[0]):
        a, b = lg[t, : t + 1], lh[t, : t + 1]
        lerr.append(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
        pa = np.exp(a - a.max()); pa /= pa.sum()
        pb = np.exp(b - b.max()); pb /= pb.sum()
        akl.append(float(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30)))))
    return float(np.mean(lerr)), float(np.mean(akl))


def gaussianity(x: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y = unit_rows(x)
    for _ in range(3):
        y = hadamard(y * rng.choice([-1.0, 1.0], size=y.shape[1]).astype(np.float32))
    d = y.shape[1]
    energy = np.sum(y * y, axis=1)
    mu = y.mean(axis=1, keepdims=True)
    sd = y.std(axis=1)
    z = (y - mu) / np.maximum(sd[:, None], 1e-12)
    return {
        "kurtosis": float(np.mean(np.mean(z ** 4, axis=1))),
        "dc_energy_fraction": float(np.mean(d * mu[:, 0] ** 2 / energy)),
        "largest_coordinate_energy_share": float(np.mean(np.max(y * y, axis=1) / energy)),
        "std_over_rms": float(np.mean(sd / np.sqrt(energy / d))),
        "rows": int(y.shape[0]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=tuple(MODEL_REVISIONS))
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--layers", default="0,4,8,12,16,20,24,27")
    ap.add_argument("--heads", default="0,3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if not KV_BIN.exists():
        raise SystemExit(f"binary missing: {KV_BIN}")
    layers = [int(x) for x in a.layers.split(",")]
    heads = [int(x) for x in a.heads.split(",")]
    with tempfile.TemporaryDirectory(prefix="codec-diag-") as tmp:
        work = Path(tmp)
        meta = dump(a.model, a.tokens, layers, heads, work / "dump")
        d = meta["head_dim"]
        rows: list[dict] = []
        gauss = {"K": [], "V": []}
        for cell in meta["cells"]:
            l, h = cell["layer"], cell["head"]
            stem = work / "dump" / f"L{l}_H{h}"
            k = read_fvecs(stem.with_name(stem.name + "_Kpost.fvecs"))
            v = read_fvecs(stem.with_name(stem.name + "_V.fvecs"))
            q = read_fvecs(stem.with_name(stem.name + "_Q.fvecs"))
            s = np.load(stem.with_name(stem.name + "_S.npy"))
            gauss["K"].append(gaussianity(k, a.seed)); gauss["V"].append(gaussianity(v, a.seed))

            def record_v(arm: str, vh: np.ndarray, vb: int) -> None:
                g, mse = fidelity(v, vh)
                rows.append({"layer": l, "head": h, "tensor": "V", "arm": arm, "bytes": vb, "g": g, "mse": mse, "verr": v_error(s, v, vh)})
                print(f"L{l}_H{h} V {arm:>8} [{vb}B] g={g:.4f} mse={mse:.4f} verr={rows[-1]['verr']:.4f}", flush=True)

            def record_k(arm: str, kh: np.ndarray, kb: int) -> None:
                g, mse = fidelity(k, kh)
                lerr, akl = k_errors(q, k, kh)
                rows.append({"layer": l, "head": h, "tensor": "K", "arm": arm, "bytes": kb, "g": g, "mse": mse, "lerr": lerr, "akl": akl})
                print(f"L{l}_H{h} K {arm:>8} [{kb}B] g={g:.4f} mse={mse:.4f} lerr={lerr:.4f} akl={akl:.2e}", flush=True)

            for kb, vb, mem in TRELLIS_COMBOS:
                kh, vh = trellis_recon(k, v, kb, vb, mem, a.seed, work)
                record_v(f"tv{vb}m{mem}", vh, trellis_bytes(d, vb, mem, key=False))
                record_k(f"tk{kb}m{mem}", kh, trellis_bytes(d, kb, mem, key=True))
            for kind in ("v4", "v4g16", "v4hg16", "v4h"):
                record_v(kind, native_recon(kind, v), native_bytes(kind, d))
            for kind in ("k8", "k8h"):
                record_k(kind, native_recon(kind, k), native_bytes(kind, d))

    def mean(tensor: str, arm: str, key: str) -> float:
        return float(np.mean([r[key] for r in rows if r["tensor"] == tensor and r["arm"] == arm]))

    summary = {"V": {}, "K": {}}
    for r in rows:
        if r["arm"] not in summary[r["tensor"]]:
            keys = ("g", "mse", "verr") if r["tensor"] == "V" else ("g", "mse", "lerr", "akl")
            summary[r["tensor"]][r["arm"]] = {"bytes": r["bytes"], **{key: mean(r["tensor"], r["arm"], key) for key in keys}}
    gsum = {t: {key: float(np.mean([g[key] for g in gauss[t]])) for key in gauss[t][0] if key != "rows"} for t in gauss}
    report = {"model": a.model, "revision": meta["revision"], "dataset_revision": DATASET_REVISION,
              "tokens": meta["tokens"], "head_dim": d, "cells": meta["cells"], "seed": a.seed,
              "summary": summary, "gaussianity": gsum, "rows": rows}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1))
    print(f"\n=== {a.model} T={meta['tokens']} cells={len(meta['cells'])} d={d} seed={a.seed} ===")
    for t in ("V", "K"):
        for arm, vals in summary[t].items():
            print(f"{t} {arm:>8} " + " ".join(f"{k}={v:.4g}" for k, v in vals.items()))
    print("gaussianity", json.dumps(gsum))
    print("DONE kv_codec_diag")
    return 0


if __name__ == "__main__":
    sys.exit(main())
