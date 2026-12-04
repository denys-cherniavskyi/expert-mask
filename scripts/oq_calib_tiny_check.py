"""scripts/oq_calibrate.py on a tiny random model: oQ calibrated on one workload's picking requests, scored like the rest.

    OMLX_PY=<python of an environment with oMLX> python scripts/oq_calib_tiny_check.py --tokenizer <model folder> \
        --work <empty folder> > runs/2026-12-01_oq_calib_tiny_check.txt

Steps (the model and its 4-bit source are built as in scripts/oq_tiny_check.py): a 2-layer OLMoE-shaped bf16
checkpoint with random weights, its 4-bit MLX conversion, a recording with the 4-bit model on GSM8K and chat, KL of a
mask variant (which writes the pick list to meta.json), oQ2.5e with oMLX's built-in calibration and oQ2.5e calibrated on
GSM8K's picking requests (scripts/oq_calibrate.py), both scored by kl_eval.py --variant-model. Checks: every draw of the
calibrated run (the imatrix and the sensitivity measurement at least) was served from GSM8K's picking requests; the
two checkpoints differ in some weight (the calibration reached the quantizer); the calibrated one is scored like any
variant. The numbers mean nothing (random weights).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import oq_tiny_check as tiny  # noqa: E402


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
              "data/prompts/chat.jsonl", "--limit", "16", "--out", str(run_dir), "--max-tokens", "96"])
    tiny.run([sys.executable, "scripts/kl_eval.py", str(run_dir), "--out", str(kl), "--budgets", "4", "--kinds", "set",
              "--no-uniform"])
    print("## 3. recorded with the 4-bit source; mask variant scored, pick list in meta.json")
    generic, calibrated = args.work / "oq25e", args.work / "oq25e-cal-gsm8k"
    tiny.run([omlx, "-c", f"from omlx.oq import quantize_oq_streaming as q; q('{src}', '{generic}', oq_level=2.5, "
                          f"enhanced=True, imatrix_cache_path='{args.work / 'imatrix.safetensors'}')"])
    out = tiny.run([omlx, "scripts/oq_calibrate.py", "--source", str(src), "--run", str(run_dir), "--pick-meta",
                    str(kl / "meta.json"), "--set", "gsm8k", "--variant", "oQ2.5e cal:gsm8k", "--oq-level", "2.5", "--imatrix-cache",
                    str(args.work / "imatrix-gsm8k.safetensors"), "--out", str(calibrated)])
    print("## 4. oQ2.5e with the built-in calibration and calibrated on GSM8K's picking requests\n" + out.splitlines()[-1])
    log = json.loads((calibrated / "calibration_calls.json").read_text())
    lengths = sorted({c["seq_length"] for c in log["calls"]})
    assert all(c["workload"] == "gsm8k" and c["rows_served"] > 0 for c in log["calls"]), log
    assert len(lengths) >= 2, f"expected the imatrix and the sensitivity draws, got lengths {lengths}"
    differ = []
    for f in sorted(generic.glob("*.safetensors")):
        a, b = mx.load(str(f)), mx.load(str(calibrated / f.name))
        differ += [k for k in a if k in b and (a[k].shape != b[k].shape or not mx.array_equal(a[k], b[k]).item())]
    assert differ, "the calibrated checkpoint equals the built-in one: the calibration did not reach the quantizer"
    for d in (generic, calibrated):
        shutil.copy(src / "chat_template.jinja", d / "chat_template.jinja") if (src / "chat_template.jinja").exists() else None
    tiny.run([sys.executable, "scripts/kl_eval.py", str(run_dir), "--out", str(kl), "--budgets", "4", "--kinds", "set",
              "--no-uniform", "--variant-model", "oQ2.5e", str(generic), "--variant-model", "oQ2.5e cal:gsm8k", str(calibrated)])
    lines = {l["variant"]: l for l in map(json.loads, (kl / "results.jsonl").read_text().splitlines())}
    assert {"oQ2.5e", "oQ2.5e cal:gsm8k"} <= set(lines), list(lines)
    print(f"## result: {len(log['calls'])} calibration draws (row lengths {lengths}) all served from the "
          f"{log['tokens']} tokens of GSM8K's picking requests; {len(differ)} tensors differ from the built-in "
          f"calibration; both checkpoints scored against the same reference")


if __name__ == "__main__":
    main()
