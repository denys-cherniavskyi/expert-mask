"""oQ (oMLX's quantize_oq_streaming) calibrated on one workload's picking requests instead of oMLX's built-in corpus.

    $OMLX_PY scripts/oq_calibrate.py --source <bf16 folder> --run runs/2026-11-25_olmoe \
        --pick-meta runs/2026-12-01_olmoe_bf16_kl/meta.json --set gsm8k --variant "oQ3e cal:gsm8k" --oq-level 3 \
        --target-bpw 3.569 --imatrix-cache models/olmoe-imatrix-gsm8k.safetensors --out models/olmoe-oq3e-cal-gsm8k-t3.569

Run with the python of an environment with oMLX (OMLX_PY). Every calibration draw oQ makes goes through
omlx.oq._load_calibration_data (the oQe imatrix, the sensitivity measurement and, where it runs, the refinement); here
that function is replaced, for this process only, by one that serves the token ids the 4-bit model saw on the picking
requests of one workload, the requests its mask was picked on (the "pick" list of --pick-meta, a kl_eval.py meta.json):
prompt and answer as recorded (traces/<id>.npz "tokens"), concatenated in the order of that list and cut into rows of
the requested length, the last partial row dropped and, when there are more rows than asked for, the seeded subset
oMLX takes from its built-in corpus (omlx/oq.py _load_builtin_calibration, seed _CALIB_SAMPLE_SEED). Nothing else of oQ
changes. Every draw is written to <out>/calibration_calls.json (the dataset oQ asked for, rows and length served), so a
checkpoint whose draws did not come from here is seen before any KL (scripts/oq_calib_confirm.py).

The imatrix cache of oQe is keyed by the name of its built-in corpus, so --imatrix-cache must be a path of this
workload's own: a cache made with the built-in corpus would otherwise be reused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def workload_ids(run: Path, pick: list[str], name: str) -> list[int]:
    """Token ids of the picking requests of workload `name`, in the order of `pick`, concatenated."""
    ids = []
    for request in pick:
        if request.split("/", 1)[0] != name:
            continue
        with np.load(run / "traces" / (request.replace("/", "__") + ".npz")) as trace:
            ids.extend(int(t) for t in trace["tokens"])
    if not ids:
        raise SystemExit(f"no picking request of workload {name} in the pick list")
    return ids


def rows(ids: list[int], num_samples: int, seq_length: int, permutation=None) -> np.ndarray:
    """[rows, seq_length]: ids cut into full rows; more rows than num_samples -> those at permutation[:num_samples]."""
    usable = len(ids) // seq_length * seq_length
    if usable == 0:
        raise ValueError(f"not enough tokens ({len(ids)} < {seq_length})")
    out = np.asarray(ids[:usable], dtype=np.int64).reshape(-1, seq_length)
    if num_samples > 0 and out.shape[0] > num_samples:
        out = out[np.asarray(permutation(out.shape[0]))[:num_samples]]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="bf16 checkpoint folder")
    parser.add_argument("--run", type=Path, required=True, help="the recording (traces/) the picking requests come from")
    parser.add_argument("--pick-meta", type=Path, required=True, help="kl_eval.py meta.json whose 'pick' lists them")
    parser.add_argument("--set", required=True, help="the workload")
    parser.add_argument("--variant", required=True, help="the name the KL run scores the checkpoint under")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oq-level", type=float, required=True)
    parser.add_argument("--target-bpw", type=float, default=None)
    parser.add_argument("--imatrix-cache", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: a new calibration never overwrites a checkpoint")
    import mlx.core as mx
    import omlx.oq as oq

    ids = workload_ids(args.run, json.loads(args.pick_meta.read_text())["pick"], args.set)
    calls = []

    def serve(tokenizer, dataset="code_multilingual", num_samples=128, seq_length=256):
        key = mx.random.key(oq._CALIB_SAMPLE_SEED)
        served = rows(ids, int(num_samples), int(seq_length), lambda n: mx.random.permutation(n, key=key).tolist())
        calls.append({"dataset_asked": dataset, "num_samples_asked": int(num_samples), "seq_length": int(seq_length),
                      "rows_served": int(served.shape[0]), "workload": args.set})
        return mx.array(served)

    oq._load_calibration_data = serve
    level = int(args.oq_level) if float(args.oq_level).is_integer() else args.oq_level
    oq.quantize_oq_streaming(str(args.source), str(args.out), oq_level=level, target_bpw=args.target_bpw, enhanced=True,
                             imatrix_cache_path=str(args.imatrix_cache))
    (args.out / "calibration_calls.json").write_text(json.dumps(
        {"variant": args.variant, "workload": args.set, "tokens": len(ids), "pick_meta": str(args.pick_meta), "calls": calls}, indent=1) + "\n")
    print(f"{args.out.name}: {len(calls)} calibration draws, all from the {len(ids)} tokens of {args.set}'s picking requests")


if __name__ == "__main__":
    main()
