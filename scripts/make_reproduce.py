"""Write scripts/reproduce.sh: every step of this work, in the order it ran, as plain commands.

    python scripts/make_reproduce.py

The commands are taken from the scripts that ran them (RUN_ORDER), not retyped: each python command of those
scripts, its continuation lines joined, the variables the script sets expanded, and the shell loops around commands
kept. What only served this machine (waiting for the GPU or for disk, pid files, logs, prints, and the stages that
only lent the GPU to another project, *_gauge_window_*) is left out. The Inkling 2 stage runs its scripts with the
python of an environment that has oMLX ($OPY); they appear as python commands under a note saying so. The
recording of OLMoE ran by hand; its command is rebuilt from runs/2026-11-25_olmoe/meta.json. Model revisions are
those the runs recorded. Run reproduce.sh from the repository root on a machine with at least 32 GB of memory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ORDER = [
    ("OLMoE: two precisions (E3)", "scripts/e3_queue.sh"),
    ("Qwen3-30B-A3B: recording, routing analysis, KL of the masks, GSM8K accuracy", "scripts/qwen_queue.sh"),
    ("Qwen3-30B-A3B, window 2: budgets, sensitivity, removal until it breaks, super experts", "scripts/qwen_window2.sh"),
    ("MATH level 5: recording, KL, accuracy on problems 0-199", "scripts/qwen_math.sh"),
    ("MATH: template or task", "scripts/math_template.sh"),
    ("Squeeze and drop together: KL along the lines of equal memory", "scripts/tiers_run.sh"),
    ("The two-bank layer: speed and the bit-for-bit check", "scripts/night_speed_then_math.sh"),
    ("Code accuracy (HumanEval, MBPP)", "scripts/code_queue.sh"),
] + [(f"Weekend queue, stage {p.stem}", f"scripts/weekend/{p.name}")
     for p in sorted((ROOT / "scripts/weekend").glob("[0-9]*.sh"))
     if not p.name.startswith("15_") and "_gauge_window" not in p.name]
RENTED = ("# Needs Qwen3-30B-A3B's BF16 weights (61.1 GB): run on Linux with one NVIDIA GPU of 80 GB or more and MLX's CUDA\n"
          "# backend (environments: scripts/rented_setup.sh); OMLX_PY is the python of an environment with oMLX 0.8.4.")
BEFORE = {
    "scripts/weekend/84_qwen_bf16_mac.sh": [
        "## The first rental: the BF16 reference of the Qwen comparisons and oQ on Qwen (scripts/v09_rented.sh)", RENTED,
        "OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} bash scripts/v09_rented.sh", ""],
    "scripts/weekend/90_math4096.sh": [
        "## The second rental: the repeat against BF16 and masks built from BF16 against oQ (scripts/v10_rented.sh)", RENTED,
        "# Its step 5 waits for runs/2026-12-01_qwen_rep (stage 89a above).",
        "OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} bash scripts/v10_rented.sh", ""],
}
NOTES = {"scripts/weekend/84_qwen_bf16_mac.sh": "# The BF16 reference is that of the first rental: link runs/2026-12-01_qwen_bf16_kl100/reference into\n"
         "# runs/2026-12-01_qwen_bf16_kl100_mac and runs/2026-12-01_qwen_bf16_tiers_kl100 first.",
         "scripts/weekend/85_agent_plain_bf16.sh": "# The BF16 reference of these answers comes from the first rental (scripts/v09_rented.sh).",
         "scripts/weekend/87_inkling64.sh": "# Inkling 2 exists only in oMLX: run this with the python of an environment that has oMLX 0.8.4\n"
         "# and its pinned mlx-lm; it reuses the reference of runs/2026-11-29_inkling_e3_kl.",
         "scripts/weekend/75_inkling.sh": "# Inkling 2 exists only in oMLX: run these with the python of an environment that has oMLX 0.8.4\n"
         "# and its pinned mlx-lm (runs/2026-11-29_inkling/meta.json, \"versions\")."}
# Stages whose work is a script of its own, called with variables the stage computes: written out here.
EXTRA = {"scripts/weekend/82_oq_calib.sh": [
    "BF16=$(python -c \"from huggingface_hub import snapshot_download as s; "
    "print(s('allenai/OLMoE-1B-7B-0125-Instruct', revision='b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e'))\" | tail -1)",
    "OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} BF16=$BF16 PY=python bash scripts/v07c_oq_calib.sh"],
    "scripts/weekend/70_oq_olmoe.sh": [
    "# oQe is made by oMLX: OMLX_PY is the python of an environment with oMLX 0.8.4; the bf16 checkpoint is its input.",
    "BF16=$(python -c \"from huggingface_hub import snapshot_download as s; "
    "print(s('allenai/OLMoE-1B-7B-0125-Instruct', revision='b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e'))\" | tail -1)",
    "OMLX_PY=${OMLX_PY:?set OMLX_PY to the python of an environment with oMLX 0.8.4} BF16=$BF16 PY=python bash scripts/v07_oq_olmoe.sh"]}
COMMON = ROOT / "scripts/weekend/common.sh"
COMMAND = re.compile(r"^\s*(?:\$O?PY|\$\{O?PY\}|\.venv/bin/python|python3?)\b.*\bscripts/\w+\.py")
ARRAY = re.compile(r"^\s*([A-Z][A-Z0-9_]*)=\((.*)\)\s*$")
ASSIGN = re.compile(r'^\s*([A-Z][A-Z0-9_]*)=("[^"]*"|\$\(.*\)|\S+)\s*(?:#.*)?$')
QWEN_META = ROOT / "runs/2026-11-26_qwen/meta.json"


def value(raw: str, env: dict[str, str]) -> str | None:
    """The value of an assignment as the script saw it; None for the script's own arguments ($1, $2)."""
    raw = raw.strip('"').replace("$(pwd)/", "")
    if raw.startswith("$(") and raw.endswith(")"):
        inner = raw[2:-1]
        if "meta.json" in inner and "['model']" in inner:
            return json.loads(QWEN_META.read_text())["model"]
        if "meta.json" in inner and "['revision']" in inner:
            return json.loads(QWEN_META.read_text())["revision"]
        if inner.startswith("cat "):
            return (ROOT / inner[4:].strip()).read_text().strip()
        if inner == "pwd":
            return "."
        return None
    if re.fullmatch(r"\$\d", raw):
        return None
    return expand(raw, env)


def joined(text: str) -> list[str]:
    out, buf = [], ""
    for line in text.splitlines():
        part = line.lstrip() if buf else line  # a continuation line's indent is layout, not a space of the command
        if line.rstrip().endswith("\\"):
            buf += part.rstrip()[:-1].rstrip() + " "
            continue
        out.append(buf + part)
        buf = ""
    return out


def expand(line: str, env: dict[str, str]) -> str:
    line = re.sub(r'"?\$\{([A-Z][A-Z0-9_]*)\[@\]\}"?', lambda m: env.get(f"{m.group(1)}[@]", m.group(0)), line)
    for _ in range(3):
        line = re.sub(r"\$\{([A-Z][A-Z0-9_]*):-([^}]*)\}", lambda m: env.get(m.group(1), m.group(2)), line)
        line = re.sub(r"\$\{?([A-Z][A-Z0-9_]*)\}?", lambda m: env.get(m.group(1), m.group(0)), line)
    return line


def commands(path: Path, env: dict[str, str]) -> list[str]:
    env = dict(env)
    out, loop = [], []
    for line in joined(path.read_text()):
        stripped = line.strip()
        array = ARRAY.match(line)
        if array:  # NAME=(...) of the stage, used as "${NAME[@]}"
            env[f"{array.group(1)}[@]"] = expand(array.group(2).strip(), env)
            continue
        guard = re.match(r"^\[[^]]*\]\s*\|\|\s*(.*)$", stripped)  # [ -s done ] || command: the command
        if guard:
            line = stripped = guard.group(1)
        m = ASSIGN.match(line)
        if m and not stripped.startswith("#"):
            v = value(m.group(2), env)
            if v is not None:
                env[m.group(1)] = v
            continue
        if re.match(r"^(for|while)\b.*;\s*do\s*$", stripped):
            loop = [stripped]
            continue
        if stripped == "done" and loop:
            if len(loop) > 1:
                out.append("\n".join([loop[0]] + [f"    {c}" for c in loop[1:]] + ["done"]))
            loop = []
            continue
        if loop and re.match(r"^[a-z_][a-z0-9_]*=", stripped):  # a loop's own variables (end=..., dir=...)
            loop.append(expand(stripped, env))
            continue
        if COMMAND.match(line):
            cmd = re.sub(r"\$\{?OPY\}?", "python", stripped)  # the oMLX environment's python: a local path in the stage
            cmd = expand(cmd, env).replace("$PY", "python").replace(".venv/bin/python", "python")
            cmd = re.sub(r"\s*(?:\|\||&&|>|2>|\|).*$", "", cmd) if not cmd.startswith("for ") else cmd
            cmd = re.sub(r"\s--min-free-gb\s+\S+", "", cmd)
            (loop if loop else out).append(cmd)
    return out


def main():
    env = {}
    for line in COMMON.read_text().splitlines():
        m = ASSIGN.match(line)
        if m and (v := value(m.group(2), env)) is not None:
            env[m.group(1)] = v
    olmoe = json.loads((ROOT / "runs/2026-11-25_olmoe/meta.json").read_text())
    prompts = " ".join(f"data/prompts/{Path(p).name}" for p in olmoe["prompts"])
    lines = ["#!/bin/bash",
             "# Every step of this work in the order it ran (written by scripts/make_reproduce.py; do not edit by hand).",
             "# Requirements: requirements-lock.txt (Python 3.12), an Apple silicon Mac with 32 GB, the models of Hugging Face",
             "# at the revisions below. Each step resumes where a stopped run left off; the whole is days of computing.",
             "set -euo pipefail", "cd \"$(dirname \"$0\")/..\"", "",
             "## Prompt and problem sets", "python scripts/build_prompts.py",
             "python scripts/build_prompts.py --n 75 --offset 50 --out data/prompts_more",
             "python scripts/build_eval_sets.py", "python scripts/build_code_eval.py", "python scripts/build_math.py", "",
             "## OLMoE: recording (E1)",
             f"python scripts/record.py --model {olmoe['model']} --revision {olmoe['revision']} --prompts {prompts} "
             f"--out runs/2026-11-25_olmoe --max-tokens {olmoe['max_tokens']}" + (" --logits" if olmoe.get("logits") else ""),
             "python scripts/analyze.py runs/2026-11-25_olmoe", ""]
    for title, script in RUN_ORDER:
        cmds = commands(ROOT / script, env) + EXTRA.get(script, [])
        lines += BEFORE.get(script, [])
        if cmds:
            lines += [f"## {title} ({script})"] + ([NOTES[script]] if script in NOTES else []) + cmds + [""]
    lines += ["## Summaries, figures and the audit of every number",
              "python scripts/e3_summary.py > runs/2026-11-26_e3_summary.md",
              "python scripts/window2_summary.py > runs/2026-11-27_qwen_window2_summary.md",
              "python scripts/tiers_summary.py > runs/2026-11-27_qwen_tiers_summary.md",
              "python scripts/math_summary.py > runs/2026-11-27_qwen_math_summary.md",
              "python scripts/code_summary.py > runs/2026-11-27_qwen_code_summary.md",
              "python scripts/e4_summary.py > runs/2026-11-27_qwen_e4_kl_summary.md",
              "python scripts/kl100_summary.py > runs/2026-11-28_qwen_kl100_summary.md",
              "python scripts/tiers_figure.py > paper/fig_tiers.tex",
              "bash scripts/audit.sh", ""]
    (ROOT / "scripts/reproduce.sh").write_text("\n".join(lines))
    print(f"scripts/reproduce.sh: {sum(1 for l in lines if l.startswith('python') or l.startswith('    python'))} commands")


if __name__ == "__main__":
    main()
