"""Build the two public parts of a release from this repository: the code repository and the dataset.

    python scripts/export_release.py                 build both into open/ and check them
    python scripts/export_release.py --dry-run       list what would go out, copy nothing
    python scripts/export_release.py --check-only    the release check on what would go out (the pre-push hook)

The public copies are never edited by hand: they are rebuilt from here.

open/expert-mask (GitHub, Apache-2.0; a rebuild keeps its .git):
  expert_mask/, the public scripts (PUBLIC_SCRIPTS: no queues or wrappers of this machine), tests/, tools/osaudit,
  paper/ (source, bibliography, figures, numbers report, the checks of claims and sources), osaudit.toml and results/ (every number of the paper
  traced), the small summaries runs/*_summary.md, README.md, DATASET_CARD.md, LICENSE, pyproject.toml, requirements.txt.
  README.md and DATASET_CARD.md are written for the public at the root of this repository and audited with the paper
  (osaudit.toml, [paper] md); the internal notes are in notes/, which never goes out.
open/expert-mask-data (Hugging Face, CC-BY-4.0):
  runs/ (recorded expert choices, KL per request, masks, accuracy per problem, logs the paper cites) and data/
  (the prompt and problem sets), without what may not go out: MATH problem texts (data/*/math.jsonl and the
  recorded MATH prompts in runs/2026-11-27_qwen_math/traces; scripts/build_math.py rebuilds them from
  EleutherAI/hendrycks_math by problem id), queue and pause logs, process files, symlinked folders. Its README.md is
  DATASET_CARD.md under the metadata header Hugging Face reads (CARD_HEADER).

Each part gets MANIFEST.json (path, bytes, sha256) and is checked with scripts/release_check.py; the build fails
on a finding. Files the paper cites (scripts/paper_numbers.py) go out unchanged, so their sha256 in
results/paper_numbers.json still holds.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SCRIPTS = [
    "agent_latency_confirm", "agent_plain_confirm", "analyze", "bf16_kl_confirm", "bf16_ref_tiny_check", "build_agent_plain", "build_code_eval", "build_eval_sets", "build_math", "build_prompts", "bytes_figure", "check_bib",
    "calib_overlap", "check_real_model", "checkpoint_size", "code_eval", "code_summary", "compare_code_runs", "compute_time", "convert_from_bf16", "e3_summary", "e4_estimate", "e4_kl",
    "e4_summary", "export_release", "gsm8k_eval", "inkling_confirm", "inkling64_confirm", "inkling_estimate", "inkling_h5", "kl100_confirm", "kl100_summary", "kl_eval",
    "kl_eval_inkling", "kl_mask_bf16", "layer_bench", "make_reproduce", "mask_bf16_confirm", "mask_bootstrap", "mask_bootstrap_confirm", "math600_confirm", "math4096_confirm", "math_continue", "math_summary", "oq_calib_confirm", "oq_calib_tiny_check", "oq_calibrate", "oq_linux", "oq_olmoe_confirm", "oq_qwen_confirm", "oq_tiny_check", "paper_numbers", "parity_check", "power_check", "qwen_bf16_confirm", "qwen_bf16_rep_confirm", "qwen_bf16_tiny_check", "record", "record_inkling",
    "release_check", "sensitivity", "speed_eval", "swap_cache_check", "tiers_acc", "tiers_figure", "tiers_kl",
    "tiers_summary", "topk_check", "trace_numbers", "window2_summary",
]
REPO = [
    "expert_mask/*.py", "tests/*.py", "tools/osaudit/**/*", "paper/main.tex", "paper/refs.bib", "paper/fig_*.tex",
    "paper/numbers_report.md", "paper/claims.md", "paper/sources.md", "paper/squeeze-or-drop.pdf", "osaudit.toml", "results/paper_numbers.json", "results/osaudit_numbers.txt", "results/*_confirm.json", "results/*_explore.json", "runs/*_summary.md", "LICENSE",
    "pyproject.toml", "requirements.txt", "requirements-lock.txt", "scripts/audit.sh", "scripts/reproduce.sh", "scripts/v07_oq_olmoe.sh", "scripts/v07c_oq_calib.sh", "scripts/v09_rented.sh", "scripts/v09_math_parallel.sh", "scripts/v10_rented.sh", "scripts/rented_setup.sh",
    "paper/checklist.md", "prereg/*.md", "explore/*.md", "README.md", "DATASET_CARD.md", ".gitignore",
] + [f"scripts/{name}.py" for name in PUBLIC_SCRIPTS]
DATA = ["runs/**/*", "data/prompts/*.jsonl", "data/prompts_more/*.jsonl", "data/prompts_agent_plain/*.jsonl", "data/prompts_rep/*.jsonl", "data/eval/*.jsonl"]
CARD_HEADER = """---
license: cc-by-4.0
language:
- en
pretty_name: Expert choices, masks and scores of mixture-of-experts models
tags:
- mixture-of-experts
- quantization
- expert-pruning
- mlx
---

"""
NOT_OUT = [re.compile(p) for p in (
    r"(^|/)math\.jsonl$",  # MATH problem texts: by problem id only
    r"^runs/2026-11-27_qwen_math/traces/",  # the recorded MATH prompts, as token ids
    r"^runs/weekend/", r"\.pid$", r"\.done$", r"\.disk$", r"_download\.log$", r"(^|/)__pycache__/", r"\.pyc$",
    r"(^|/)\.DS_Store$", r"\.tmp(\.npz)?$",
)]


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def selected(patterns: list[str]) -> list[Path]:
    """Files under ROOT matching the patterns, without what may not go out; symlinks and their contents are left out."""
    out = set()
    for pattern in patterns:
        for p in ROOT.glob(pattern):
            rel = p.relative_to(ROOT)
            if p.is_symlink() or any(part.is_symlink() for part in [ROOT / Path(*rel.parts[:i]) for i in range(1, len(rel.parts))]):
                continue
            if p.is_file() and not any(r.search(str(rel)) for r in NOT_OUT):
                out.add(rel)
    return sorted(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(name: str, files: list[Path], out: Path, dry: bool, readme: str | None = None) -> tuple[int, int]:
    """Copy the files into out with MANIFEST.json; readme, when given, is written as out/README.md."""
    size = sum((ROOT / f).stat().st_size for f in files)
    print(f"{name}: {len(files)} files, {size / 1e6:.1f} MB")
    if dry:
        return len(files), size
    if out.exists():  # a rebuild replaces the files but keeps the public repository's own .git
        for child in out.iterdir():
            if child.name == ".git":
                continue
            shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    manifest = []
    for rel in files:
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, target)
        manifest.append({"path": str(rel), "bytes": (ROOT / rel).stat().st_size, "sha256": sha256(ROOT / rel)})
    if readme is not None:
        (out / "README.md").write_text(readme)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return len(files), size


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "open")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="run the release check on the files that would go out, copy nothing")
    args = parser.parse_args()
    repo, data = selected(REPO), selected(DATA)
    # a file the paper cites that goes out in neither part leaves its numbers unchecked outside: a finding
    cited = set(module("paper_numbers").inputs())
    left_out = [f"{c}:1: cited by the paper but not in the release" for c in sorted(cited)
                if Path(c) not in data and Path(c) not in repo]
    if args.check_only:
        check = module("release_check")
        found = left_out + [f for rel in repo + data for f in check.findings(ROOT / rel, str(rel))]
        print("\n".join(found) if found else f"release check: clean ({len(repo) + len(data)} files that would go out)")
        sys.exit(1 if found else 0)
    for c in left_out:
        print(c)
    if left_out and not args.dry_run:
        sys.exit(1)
    build("expert-mask (code)", repo, args.out / "expert-mask", args.dry_run)
    build("expert-mask-data (dataset)", data, args.out / "expert-mask-data", args.dry_run,
          readme=CARD_HEADER + (ROOT / "DATASET_CARD.md").read_text())
    if args.dry_run:
        return
    check = module("release_check")
    found = [f for part in ("expert-mask", "expert-mask-data") for p in sorted((args.out / part).rglob("*"))
             if p.is_file() and ".git" not in p.relative_to(args.out / part).parts
             for f in check.findings(p, f"{part}/{p.relative_to(args.out / part)}")]
    for f in found:
        print(f)
    print(f"release check: {len(found)} findings" if found else "release check: clean")
    sys.exit(1 if found or left_out else 0)


if __name__ == "__main__":
    main()
