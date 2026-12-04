"""The v0.7 pipeline on a tiny random model: an oQ quantization scored by KL and accuracy like our variants.

    OMLX_PY=<python of an environment with oMLX> python scripts/oq_tiny_check.py --tokenizer <model folder> \
        --work <empty folder> > runs/2026-11-28_oq_tiny_check.txt

Steps, each as in v0.7 (scripts/v07_oq_olmoe.sh), on a 2-layer OLMoE-shaped model with random weights:
1. the bf16 checkpoint, with the tokenizer and chat template of --tokenizer (any chat model; its vocabulary size is
   used);
2. its 4-bit MLX conversion, the source the runs are recorded with (as mlx-community's 4-bit OLMoE);
3. oQ2.5e of the bf16 checkpoint, made by oMLX's quantize_oq_streaming in its own environment (OMLX_PY), into a
   folder of its own;
4. recording (scripts/record.py), KL of a mask variant and of the oQ checkpoint against the same reference
   (scripts/kl_eval.py --variant-model), accuracy of both on three GSM8K problems (scripts/gsm8k_eval.py
   --variant-model).
The numbers mean nothing (random weights); the check is that every step runs and that the oQ checkpoint loads in
this repository's mlx-lm and is measured the same way (expert bits per weight, KL, accuracy).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(model_type="olmoe", hidden_size=128, num_hidden_layers=2, intermediate_size=64, num_attention_heads=4,
              num_key_value_heads=4, rms_norm_eps=1e-6, num_experts=16, num_experts_per_tok=2,
              max_position_embeddings=2048, rope_theta=10000.0, tie_word_embeddings=False, norm_topk_prob=False)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja")


def run(cmd: list[str], **kw) -> str:
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)
    lines = [l for l in (out.stdout + out.stderr).splitlines() if "regex pattern" not in l and "Redirects" not in l]
    if out.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}\n" + "\n".join(lines[-20:]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    omlx = os.environ.get("OMLX_PY")
    if not omlx:
        raise SystemExit("set OMLX_PY to the python of an environment with oMLX")
    if args.work.exists() and any(args.work.iterdir()):
        raise SystemExit(f"{args.work} is not empty")
    args.work.mkdir(parents=True, exist_ok=True)
    src, src4, oq = args.work / "bf16", args.work / "4bit", args.work / "oq25e"
    vocab = json.loads((args.tokenizer / "config.json").read_text())["vocab_size"]
    build = f"""
import json
from pathlib import Path
import mlx.core as mx
from mlx_lm import convert
from mlx_lm.models import olmoe
from mlx_lm.utils import save_config, save_model
cfg = {({**CONFIG, "vocab_size": vocab})!r}
mx.random.seed(0)
model = olmoe.Model(olmoe.ModelArgs.from_dict(cfg))
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
save_model(Path("{src}"), model)
save_config({{**cfg, "architectures": ["OlmoeForCausalLM"], "torch_dtype": "bfloat16"}}, Path("{src}") / "config.json")
"""
    print("## 1. bf16 checkpoint\n" + run([sys.executable, "-c", build]))
    for name in TOKENIZER_FILES:
        if (args.tokenizer / name).exists():
            shutil.copy(args.tokenizer / name, src / name)
    print("## 2. 4-bit source\n" + run([sys.executable, "-c", f"from mlx_lm import convert; convert('{src}', '{src4}', quantize=True, q_bits=4, q_group_size=64)"]))
    shutil.copy(src / "chat_template.jinja", src4 / "chat_template.jinja") if (src / "chat_template.jinja").exists() else None
    quantize = (f"from omlx.oq import quantize_oq_streaming; quantize_oq_streaming('{src}', '{oq}', oq_level=2.5, enhanced=True, "
                f"imatrix_cache_path='{args.work / 'imatrix.safetensors'}', imatrix_num_samples=8, imatrix_seq_length=64)")
    run([omlx, "-c", quantize])
    q = json.loads((oq / "config.json").read_text()).get("quantization", {})
    formats = sorted({(v.get("bits"), v.get("group_size"), v.get("mode", "affine")) for v in q.values() if isinstance(v, dict)})
    print(f"## 3. oQ2.5e: per-module formats {formats}")
    if (src / "chat_template.jinja").exists():
        shutil.copy(src / "chat_template.jinja", oq / "chat_template.jinja")
    run_dir, kl, acc = args.work / "run", args.work / "kl", args.work / "acc"
    print("## 4. recording\n" + run([sys.executable, "-I", "scripts/record.py", "--model", str(src4), "--prompts", "data/prompts/gsm8k.jsonl",
                                      "data/prompts/chat.jsonl", "--limit", "4", "--out", str(run_dir), "--max-tokens", "16"]).splitlines()[-1])
    out = run([sys.executable, "scripts/kl_eval.py", str(run_dir), "--out", str(kl), "--budgets", "4", "--kinds", "set", "--no-uniform",
               "--variant-model", "oQ2.5e", str(oq)])
    print("## 5. KL\n" + "\n".join(l for l in out.splitlines() if l.startswith(("[", "oQ", "teacher"))))
    out = run([sys.executable, "scripts/gsm8k_eval.py", "--masks", str(kl / "meta.json"), "--out", str(acc), "--start", "0", "--end", "3",
               "--max-tokens", "8", "--batch", "4", "--variants", "4-bit", "4/2 hot=4 mask=set:gsm8k", "--variant-model", "oQ2.5e", str(oq)])
    print("## 6. accuracy\n" + "\n".join(l for l in out.splitlines() if "problems" in l))
    lines = [json.loads(l) for l in (kl / "results.jsonl").read_text().splitlines()]
    oq_line = next(l for l in lines if l["variant"] == "oQ2.5e")
    print(f"## result: oQ2.5e loads in mlx-lm of this repository; experts at {oq_line['bits_per_weight']:.2f} bits per weight, "
          f"{len(oq_line['requests'])} requests scored against the reference; every step ran")


if __name__ == "__main__":
    main()
