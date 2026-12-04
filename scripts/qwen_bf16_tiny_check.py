"""The rented-machine path of v0.9 on a tiny random Qwen3-MoE: bf16 reference only, 3 bits from bf16, oQ, scored at home.

    OMLX_PY=<python of an environment with oMLX> python scripts/qwen_bf16_tiny_check.py --tokenizer <Qwen folder> \
        --work <empty folder> > runs/2026-12-01_qwen_bf16_tiny_check.txt

Steps, on a 2-layer qwen3_moe model with random weights and the tokenizer of --tokenizer:
1. the bf16 checkpoint and its 4-bit MLX conversion (the source the runs are recorded with);
2. a recording with the 4-bit source;
3. kl_eval.py --reference-only with the bf16 checkpoint as the reference: reference files and nothing else (what the
   rented machine computes for Qwen3-30B-A3B, whose bf16 weights do not fit this Mac);
4. the experts at 3 bits made once from bf16, the rest as the source (scripts/convert_from_bf16.py), sized against
   the memory of all-3bit (scripts/checkpoint_size.py);
5. oQ2.5e of the bf16 checkpoint (scripts/oq_linux.py, OMLX_PY): the qwen3_moe path of oQ, with Metal's parts
   replaced where there is no Metal;
6. kl_eval.py again on the same folder: the reference reused (none computed), the 4-bit source, uniform 3 bits, a mask
   variant, the 3-bit-from-bf16 checkpoint and oQ2.5e scored against it.
The numbers mean nothing (random weights); the check is that every step runs and the pieces fit together.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import oq_tiny_check as tiny  # noqa: E402

CONFIG = dict(model_type="qwen3_moe", hidden_size=128, num_hidden_layers=2, intermediate_size=256, num_attention_heads=4,
              num_experts=16, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[], moe_intermediate_size=64,
              rms_norm_eps=1e-6, num_key_value_heads=2, head_dim=32, rope_theta=1000000.0, tie_word_embeddings=False,
              max_position_embeddings=4096, norm_topk_prob=True)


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
    src, src4, from_bf16, oq = (args.work / n for n in ("bf16", "4bit", "experts3-from-bf16", "oq25e"))
    vocab = json.loads((args.tokenizer / "config.json").read_text())["vocab_size"]
    build = f"""
from pathlib import Path
import mlx.core as mx
from mlx_lm.models import qwen3_moe
from mlx_lm.utils import save_config, save_model
cfg = {({**CONFIG, "vocab_size": vocab})!r}
mx.random.seed(0)
model = qwen3_moe.Model(qwen3_moe.ModelArgs.from_dict(cfg))
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
save_model(Path("{src}"), model)
save_config({{**cfg, "architectures": ["Qwen3MoeForCausalLM"], "torch_dtype": "bfloat16"}}, Path("{src}") / "config.json")
"""
    tiny.run([sys.executable, "-c", build])
    for name in tiny.TOKENIZER_FILES:
        if (args.tokenizer / name).exists():
            shutil.copy(args.tokenizer / name, src / name)
    tiny.run([sys.executable, "-c", f"from mlx_lm import convert; convert('{src}', '{src4}', quantize=True, q_bits=4, q_group_size=64)"])
    q4 = json.loads((src4 / "config.json").read_text())["quantization"]
    print(f"## 1. bf16 checkpoint and its 4-bit source; per-module settings of the source: "
          f"{sorted({(v['bits'], v['group_size']) for v in q4.values() if isinstance(v, dict)})}")
    run_dir, kl = args.work / "run", args.work / "kl"
    tiny.run([sys.executable, "-I", "scripts/record.py", "--model", str(src4), "--prompts", "data/prompts/gsm8k.jsonl",
              "data/prompts/chat.jsonl", "--limit", "4", "--out", str(run_dir), "--max-tokens", "16"])
    print("## 2. recorded with the 4-bit source")
    out = tiny.run([sys.executable, "scripts/kl_eval.py", str(run_dir), "--out", str(kl), "--budgets", "8", "--kinds", "set",
                    "--reference-model", str(src), "--reference-only"])
    refs = sorted((kl / "reference").glob("*.npz"))
    assert refs and not (kl / "results.jsonl").exists(), (refs, out)
    print(f"## 3. --reference-only: {len(refs)} reference files, no variant scored")
    tiny.run([sys.executable, "scripts/convert_from_bf16.py", "--bf16", str(src), "--source4", str(src4), "--expert-bits", "3",
              "--out", str(from_bf16)])
    made = json.loads((from_bf16 / "config.json").read_text())["quantization"]
    size = json.loads(tiny.run([sys.executable, "scripts/checkpoint_size.py", str(from_bf16), "--partner", str(src4),
                                "--partner-expert-bpw", "3.5", "--tolerance", "0.001"]).splitlines()[-1])
    assert size["matches"], size
    print(f"## 4. experts at 3 bits from bf16: per-module settings {sorted({(v['bits'], v['group_size']) for v in made.values() if isinstance(v, dict)})}; "
          f"{size['ratio']:.5f} of the memory of all-3bit")
    out = tiny.run([omlx, "scripts/oq_linux.py", "--source", str(src), "--out", str(oq), "--oq-level", "2.5",
                    "--imatrix-cache", str(args.work / "imatrix.safetensors")])
    print("## 5. oQ2.5e of the bf16 checkpoint made (qwen3_moe, scripts/oq_linux.py)\n" + out.splitlines()[-1])
    for d in (from_bf16, oq):
        if (src4 / "chat_template.jinja").exists() and not (d / "chat_template.jinja").exists():
            shutil.copy(src4 / "chat_template.jinja", d / "chat_template.jinja")
    out = tiny.run([sys.executable, "scripts/kl_eval.py", str(run_dir), "--out", str(kl), "--budgets", "8", "--kinds", "set",
                    "--reference-model", str(src), "--variant-model", "3-bit from bf16", str(from_bf16),
                    "--variant-model", "oQ2.5e", str(oq)])
    computed = re.search(r"\((\d+) computed now", out)
    assert computed and computed.group(1) == "0", out
    lines = {l["variant"]: l for l in map(json.loads, (kl / "results.jsonl").read_text().splitlines())}
    for v in ("4-bit", "all-3bit", "3-bit from bf16", "oQ2.5e"):
        assert v in lines and min(r["kl"] for r in lines[v]["requests"].values()) > 0, (v, list(lines))
    print("## 6. scored against the reused bf16 reference (0 reference files computed): "
          + ", ".join(f"{v} {sum(r['kl'] for r in lines[v]['requests'].values()) / len(lines[v]['requests']):.4f}"
                      for v in ("4-bit", "all-3bit", "3-bit from bf16", "oQ2.5e")))
    print("## result: every step of the rented-machine path ran on qwen3_moe and the pieces fit together")


if __name__ == "__main__":
    main()
