#!/usr/bin/env python3
"""Generate the RULER samples of the long-context evaluation (results/PREREG-longctx.md).

Runs RULER's own `scripts/data/prepare.py` (pinned commit) once per model, length and
task, in RULER's environment, with the model's own tokenizer, the base (completion)
template and a fixed seed, and records the sha256 of every data source and every
generated file. The samples themselves are not redistributed (the essay haystack is
third-party text); the hashes, the commit and the seeds regenerate them.

Environment:
  ULTRAVEC_RULER_SOURCE   a RULER tree at the pinned commit whose
                          scripts/data/synthetic/json holds the four data files
  ULTRAVEC_RULER_PYTHON   the python of RULER's environment (nltk, wonderwords, ...)
  NLTK_DATA               where nltk's punkt data lives
  HF_HOME                 the Hugging Face cache with the pinned model snapshots

The RULER tree carries one patch, integrations/ruler/qa-retry-floor.patch. RULER's QA retry
loop lowers the document count of a sample that does not fit; for HotpotQA sample 7 under
Mistral's tokenizer at 4K it lowers the count below the question's own documents, where no
sample can be built, and does not terminate. With the patch the loop stops at the question's
own documents and raises an error if even those do not fit; every sample that fits without
the patch is byte-identical. The script refuses an unpatched tree.

Usage
  python3 scripts/ruler_samples.py --out DIR --seed 42 --num-samples 30
  python3 scripts/ruler_samples.py --out DIR --seed 777 --num-samples 2 --qa-offset 5000   # pilot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from quality_protocol import quality_models  # noqa: E402

RULER_COMMIT = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
         "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
# Each model's lengths: native context only, no RoPE scaling (PREREG Sec. 2).
LENGTHS = {
    "Qwen/Qwen2.5-7B-Instruct": (4096, 8192, 16384, 32768),
    "mistralai/Mistral-7B-v0.1": (4096, 8192),
    "NousResearch/Meta-Llama-3-8B": (4096, 8192),
}
DATA_FILES = ("PaulGrahamEssays.json", "squad.json", "hotpotqa.json", "english_words.json")
SOURCES = {
    "PaulGrahamEssays.json": "RULER download_paulgraham_essay.py over the URL list at the pinned commit",
    "squad.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
    "hotpotqa.json": "hotpotqa/hotpot_qa (config distractor, split validation) via the HF datasets server, "
                     "written in the original hotpot_dev_distractor_v1.json layout",
    "english_words.json": "RULER git-LFS object at the pinned commit",
}


QA_FILE = "scripts/data/synthetic/qa.py"
QA_PATCH = ROOT / "integrations/ruler/qa-retry-floor.patch"
QA_SHA256 = {"upstream": "f00c0b59cf8698e90831bbf461c2c4f40f2a30f2469534c27455808c717281d0",
             "patched": "fe4e55a9f68bb85dc4174b1e12a59ecc4ff23753e986f170eaab99ed057ef015"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(model_id: str, revision: str) -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ["HF_HOME"]) / "hub")
    path = hub / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
    if not (path / "tokenizer_config.json").is_file():
        raise SystemExit(f"tokenizer snapshot missing: {path}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-samples", type=int, default=30)
    ap.add_argument("--qa-offset", type=int, default=0, help="first question index of the QA tasks (pilot: 5000)")
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    source = Path(os.environ["ULTRAVEC_RULER_SOURCE"])
    python = os.environ["ULTRAVEC_RULER_PYTHON"]
    commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], text=True, capture_output=True).stdout.strip()
    qa_sha = sha256(source / QA_FILE)
    if qa_sha != QA_SHA256["patched"]:
        state = "unpatched" if qa_sha == QA_SHA256["upstream"] else "unknown"
        raise SystemExit(f"{source / QA_FILE} is {state} ({qa_sha}); apply {QA_PATCH.relative_to(ROOT)} first")
    data_dir = source / "scripts/data/synthetic/json"
    hashes = {name: sha256(data_dir / name) for name in DATA_FILES}
    models = quality_models()
    chosen = [m for m in models.values() if not a.models or m.id in a.models.split(",")]
    env = dict(os.environ, PATH=str(Path(python).parent) + os.pathsep + os.environ.get("PATH", ""))
    record: dict[str, object] = {"ruler_commit": RULER_COMMIT, "ruler_tree_commit": commit or "not a git checkout",
                                 "seed": a.seed, "num_samples": a.num_samples, "qa_offset": a.qa_offset,
                                 "template": "base", "data_sha256": hashes, "data_sources": SOURCES,
                                 "ruler_patches": {QA_FILE: {"patch": str(QA_PATCH.relative_to(ROOT)),
                                                             "patch_sha256": sha256(QA_PATCH),
                                                             "upstream_sha256": QA_SHA256["upstream"],
                                                             "patched_sha256": qa_sha}},
                                 "files": {}}
    for model in chosen:
        tok = snapshot(model.id, model.revision)
        for length in LENGTHS[model.id]:
            for task in TASKS:
                out = a.out / model.tag / str(length)
                target = out / task / "validation.jsonl"
                if not target.is_file():
                    if task.startswith("qa") and a.qa_offset:
                        # prepare.py passes --pre_samples only when chunking; the pilot calls the
                        # QA generator itself to start from a disjoint question index
                        cmd = _qa_command(source, python, out, task, tok, length, a)
                    else:
                        cmd = [python, str(source / "scripts/data/prepare.py"), "--save_dir", str(out),
                               "--benchmark", "synthetic", "--task", task, "--tokenizer_path", str(tok),
                               "--tokenizer_type", "hf", "--max_seq_length", str(length),
                               "--model_template_type", "base", "--num_samples", str(a.num_samples),
                               "--random_seed", str(a.seed)]
                    done = subprocess.run(cmd, cwd=source / "scripts/data", env=env, capture_output=True, text=True)
                    if done.returncode or not target.is_file():
                        raise RuntimeError(f"{model.id} {length} {task}: generation failed\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
                rows = target.read_text(encoding="utf-8").splitlines()
                if len(rows) != a.num_samples:
                    raise RuntimeError(f"{target}: {len(rows)} samples, expected {a.num_samples}")
                record["files"][f"{model.tag}/{length}/{task}"] = sha256(target)
                print(f"{model.tag} {length} {task}: {len(rows)} samples", flush=True)
    versions = subprocess.run([python, "-c", "import json; from importlib import metadata as m; print(json.dumps("
                               "{p: m.version(p) for p in ('nltk','wonderwords','transformers','tokenizers','numpy','scipy')}))"],
                              text=True, capture_output=True, check=True).stdout
    record["ruler_environment"] = json.loads(versions)
    (a.out / "samples-manifest.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def _qa_command(source: Path, python: str, out: Path, task: str, tok: Path, length: int, a) -> list[str]:
    constants = {}
    exec((source / "scripts/data/synthetic/constants.py").read_text(), constants)
    qa = constants["TASKS"]["qa"]
    template = qa["template"] + qa["answer_prefix"]
    dataset = "squad" if task == "qa_1" else "hotpotqa"
    return [python, str(source / "scripts/data/synthetic/qa.py"), "--save_dir", str(out), "--save_name", task,
            "--subset", "validation", "--tokenizer_path", str(tok), "--tokenizer_type", "hf",
            "--max_seq_length", str(length), "--tokens_to_generate", str(qa["tokens_to_generate"]),
            "--num_samples", str(a.num_samples), "--random_seed", str(a.seed), "--pre_samples", str(a.qa_offset),
            "--dataset", dataset, "--template", template]


if __name__ == "__main__":
    sys.exit(main())
