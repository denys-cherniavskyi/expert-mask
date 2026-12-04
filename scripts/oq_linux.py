"""oMLX's quantize_oq_streaming on a machine without Metal (Linux with MLX's CUDA or CPU backend), for v0.9.

    $OMLX_PY scripts/oq_linux.py --source <bf16 folder> --out <folder> --oq-level 3 --imatrix-cache <path>

oQ has two parts written for Metal only (omlx/oq.py, oMLX 526c9c78): the weighted least-squares refit of scales and
offsets picks a Metal kernel whenever the default device is a GPU, and the Hessian code refinement of a finished oQe
build runs a Metal kernel. Without Metal, for this process only, the refit is given oMLX's own generic version
(_weighted_lsq_refit, which oMLX itself uses on any other device) and the refinement is skipped, as oMLX itself skips it
for builds calibrated through a proxy, which is how the OLMoE checkpoints of v0.7 were made on the 32 GB Mac. The two
refits do not give quite the same codes: on a tiny random model 13 of 59 tensors differ, each in at most 0.1% of its
scales and offsets, a few of those by much more than rounding (runs/2026-12-01_oq_linux_tiny_check.txt). What that does to the drift of a real oQ checkpoint is measured
on OLMoE in stage 82 (prereg/oq_calib.md, reported: oQ3e with the generic refit against the oQ3e of stage 70).
--as-if-no-metal makes the replacements on a Mac too, for that check. With Metal and without it nothing is replaced.
What was replaced is written to <out>/oq_linux.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oq-level", type=float, required=True)
    parser.add_argument("--target-bpw", type=float, default=None)
    parser.add_argument("--imatrix-cache", required=True)
    parser.add_argument("--as-if-no-metal", action="store_true", help="test on a Mac: make the replacements anyway")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    import mlx.core as mx
    import omlx.oq as oq

    metal = mx.metal.is_available() and not args.as_if_no_metal
    replaced = []
    if not metal:
        oq._weighted_lsq_refit_metal = oq._weighted_lsq_refit
        replaced.append("_weighted_lsq_refit_metal -> _weighted_lsq_refit")

        def no_refine(*_, **__):
            return {"status": "skipped", "reason": "no Metal (scripts/oq_linux.py)"}

        oq._refine_oqe_output = no_refine
        replaced.append("_refine_oqe_output skipped")
    level = int(args.oq_level) if float(args.oq_level).is_integer() else args.oq_level
    oq.quantize_oq_streaming(args.source, str(args.out), oq_level=level, target_bpw=args.target_bpw, enhanced=True,
                             imatrix_cache_path=args.imatrix_cache)
    (args.out / "oq_linux.json").write_text(json.dumps(
        {"metal": metal, "device": str(mx.default_device()), "mlx": mx.__version__, "replaced": replaced}, indent=1) + "\n")
    print(f"{args.out.name}: oQ{level} made on {mx.default_device()} (Metal: {metal}); replaced: {replaced or 'nothing'}")


if __name__ == "__main__":
    main()
