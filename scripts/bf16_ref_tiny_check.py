"""kl_eval.py --reference-model on a tiny random model: the reference comes from the bf16 checkpoint, not the source.

    python scripts/bf16_ref_tiny_check.py --tokenizer <model folder> --work <empty folder> > runs/2026-12-01_bf16_ref_tiny_check.txt

Steps (the model and its 4-bit source are built as in scripts/oq_tiny_check.py): a 2-layer OLMoE-shaped bf16
checkpoint with random weights, its 4-bit MLX conversion, a recording with the 4-bit model, then kl_eval.py with
--reference-model <bf16> and the bf16 checkpoint also scored as a variant (--variant-model). Checks: the bf16
variant scores KL 0 and top-1 1 against its own reference (so the reference is the bf16 model's); the 4-bit source,
now a variant, scores KL above 0; a mask variant of the source is scored as before. The numbers mean nothing
(random weights).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("oq_tiny_check", ROOT / "scripts" / "oq_tiny_check.py")
tiny = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tiny)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if args.work.exists() and any(args.work.iterdir()):
        raise SystemExit(f"{args.work} is not empty")
    args.work.mkdir(parents=True, exist_ok=True)
    src, src4 = args.work / "bf16", args.work / "4bit"
    vocab = json.loads((args.tokenizer / "config.json").read_text())["vocab_size"]
    build = f"""
from pathlib import Path
import mlx.core as mx
from mlx_lm.models import olmoe
from mlx_lm.utils import save_config, save_model
cfg = {({**tiny.CONFIG, "vocab_size": vocab})!r}
mx.random.seed(0)
model = olmoe.Model(olmoe.ModelArgs.from_dict(cfg))
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
save_model(Path("{src}"), model)
save_config({{**cfg, "architectures": ["OlmoeForCausalLM"], "torch_dtype": "bfloat16"}}, Path("{src}") / "config.json")
"""
    tiny.run([sys.executable, "-c", build])
    for name in tiny.TOKENIZER_FILES:
        if (args.tokenizer / name).exists():
            shutil.copy(args.tokenizer / name, src / name)
    tiny.run([sys.executable, "-c", f"from mlx_lm import convert; convert('{src}', '{src4}', quantize=True, q_bits=4, q_group_size=64)"])
    print("## 1-2. bf16 checkpoint and its 4-bit source built")
    run_dir, kl = args.work / "run", args.work / "kl"
    tiny.run([sys.executable, "-I", "scripts/record.py", "--model", str(src4), "--prompts", "data/prompts/gsm8k.jsonl",
              "data/prompts/chat.jsonl", "--limit", "4", "--out", str(run_dir), "--max-tokens", "16"])
    print("## 3. recorded with the 4-bit source")
    out = tiny.run([sys.executable, "scripts/kl_eval.py", str(run_dir), "--out", str(kl), "--budgets", "4", "--kinds", "set",
                    "--no-uniform", "--reference-model", str(src), "--variant-model", "bf16", str(src)])
    print("## 4. KL against the bf16 reference\n" + "\n".join(
        l.replace(str(src), "<bf16>") for l in out.splitlines() if l.startswith(("[", "bf16", "4-bit"))))
    lines = {l["variant"]: l for l in map(json.loads, (kl / "results.jsonl").read_text().splitlines())}
    bf16 = [row for row in lines["bf16"]["requests"].values()]
    four = [row for row in lines["4-bit"]["requests"].values()]
    assert max(abs(r["kl"]) for r in bf16) < 1e-5 and min(r["top1"] for r in bf16) == 1.0, bf16
    assert min(r["kl"] for r in four) > 0, four
    assert any(v.startswith("4/2 hot=4") for v in lines), list(lines)
    meta = json.loads((kl / "meta.json").read_text())
    assert meta["reference"]["model"] == str(src)
    print(f"## result: the bf16 checkpoint scores KL {max(abs(r['kl']) for r in bf16):.1e} at most and top-1 1.0 against "
          f"the reference, so the reference is its own; the 4-bit source scores KL {sum(r['kl'] for r in four) / len(four):.4f} "
          f"on average; the mask variant is scored against the same reference")


if __name__ == "__main__":
    main()
