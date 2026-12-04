"""E4 without the model: how much of the gap between the own workload mask and the best fixed mask of the answer
a cheap predictor that sees only the prompt closes.

    nice -n 10 .venv/bin/python -I scripts/e4_estimate.py runs/2026-11-26_qwen --out runs/2026-11-27_qwen_e4_estimate

Coverage of a mask (as recall in scripts/analyze.py) = share of the answer's expert choices (decode rows, every
(token, layer, expert) choice counts once) whose expert is in the hot set of its layer. Budgets H = experts kept per
layer (default 64 and 32 of 128).

Split as scripts/kl_eval.py: within each prompt set the first half of the requests (recording order) is the pick
half, the second half is evaluated. Everything below is fitted on the pick half and scored on the evaluated half.

Masks, per layer, H experts:
  own          the set's mask of kl_eval.py: the experts the pick half of the request's own set uses most on its
               answers (every request weighted equally), ties to the lower index (expert_mask/mixed.py);
  set by prefill    1(a): the set guessed by the nearest centroid of prefill routing (per-layer shares of the
               experts chosen while reading the prompt, cosine), then that set's own mask;
  set by text  1(b): the set guessed by the nearest centroid of character 3-gram counts of the prompt text
               (hashed, log counts, cosine) -- a stand-in for a small text model -- then that set's own mask;
  prefill      2(a): the experts chosen most while reading this prompt;
  blend        2(b): own-set answer shares + lambda * this prompt's prefill shares, lambda per set and budget
               picked on the pick half with the own-set mask left one out (lambda = 0 is the own mask);
  oracle       the experts this request's own answer uses most (the best fixed mask; it sees the answer).
Paired against own per request: mean difference, sign-flip p (scripts/window2_summary.py), Holm over all rows.
Also how many experts per layer the blend mask takes in that the own mask does not (what a per-request switch moves).

Check first: scripts/analyze.py's set-global (leave one out over all requests with answers of at least 32
tokens) and oracle are recomputed with its own functions and random tie-breaking in its call order, and compared
with the numbers in <run>/report.md; the script stops if they differ by more than the rounding of the report.

Writes <out>/results.json and <out>/summary.md. No model, numpy only.
"""

import argparse
import importlib.util
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


an = module("analyze")
kl = module("kl_eval")
w2 = module("window2_summary")

NGRAM = 3
BUCKETS = 1 << 16
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
REPORT_BUDGETS = (8, 16, 32, 48, 64)  # the budgets of report.md, in the order analyze.py drew its random ties


def shares(counts):
    """[layers, E] counts -> per-layer shares (rows of zeros stay zero)."""
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros(counts.shape, dtype=np.float64), where=total > 0)


def top_set(scores, budget):
    """[layers, E] -> [layers, E] bool, the `budget` largest per layer, ties to the lower index (mixed.top_experts)."""
    order = np.argsort(-scores, axis=-1, kind="stable")[:, :budget]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=-1)
    return mask


def coverage(mask, decode_counts):
    total = decode_counts.sum()
    return float((decode_counts * mask).sum() / total) if total else float("nan")


def text_vector(text):
    """Hashed character 3-gram log counts, L2-normalised."""
    text = text.lower()
    keys = [zlib.crc32(text[i : i + NGRAM].encode()) % BUCKETS for i in range(len(text) - NGRAM + 1)]
    v = np.log1p(np.bincount(np.array(keys, dtype=np.int64), minlength=BUCKETS).astype(np.float64)) if keys else np.zeros(BUCKETS)
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def nearest(vector, centroids):
    """Name of the centroid with the largest cosine to `vector` (both unit length); ties to the first name."""
    names = list(centroids)
    return names[int(np.argmax([float(vector @ centroids[n]) for n in names]))]


def blend_scores(set_share, prefill_share, lam):
    return set_share + lam * prefill_share


def load(run, prompts):
    texts = {}
    for path in sorted(prompts.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            texts[item["id"]] = "\n".join(m["content"] for m in item["messages"])
    meta = json.loads((run / "meta.json").read_text())
    ids = [json.loads(line)["id"] for line in (run / "outputs.jsonl").read_text().splitlines()]
    path = lambda rid: run / "traces" / (rid.replace("/", "__") + ".npz")
    num_experts = 0
    for rid in ids:  # two passes, so that only the counts stay in memory
        with np.load(path(rid)) as data:
            num_experts = max(num_experts, int(data["experts"].max()) + 1)
    requests = []
    for rid in ids:
        with np.load(path(rid)) as data:
            experts, p = data["experts"], int(data["prompt_len"])
        requests.append({
            "id": rid, "set": rid.split("/")[0], "prompt_len": p, "answer_len": len(experts) - p,
            "prefill": an.counts(experts[:p], num_experts), "decode": an.counts(experts[p:], num_experts),
            "text": texts[rid],
        })
    return meta, requests, num_experts


def report_numbers(path):
    """{budget: {set: {column: value}}} from the H2 tables of an analyze.py report."""
    out, budget = {}, None
    header = None
    for line in path.read_text().splitlines():
        if line.startswith("## H3"):
            break
        m = re.match(r"### Budget (\d+) of", line)
        if m:
            budget, header = int(m.group(1)), None
            out[budget] = {}
            continue
        if budget is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == "Set":
            header = cells
        elif header and not cells[0].startswith("---"):
            out[budget][cells[0]] = {h: (float(c.split("%")[0]) / 100 if "%" in c else None) for h, c in zip(header[1:], cells[1:])}
    return out


def reproduce(requests, num_experts, min_answer=32):
    """analyze.py's set-global and oracle recall, its random ties drawn in its own order."""
    rng = np.random.default_rng(0)
    per = [r for r in requests if r["answer_len"] >= min_answer]
    sets = sorted({r["set"] for r in per})
    all_decode = np.stack([r["decode"] for r in per]).sum(axis=0)
    set_decode = {n: np.stack([r["decode"] for r in per if r["set"] == n]).sum(axis=0) for n in sets}
    values = {}
    for r in per:
        d = r["decode"]
        for b in REPORT_BUDGETS:
            masks = {
                "prefill-count": an.top_mask(r["prefill"], b, rng),
                "set-global": an.top_mask(set_decode[r["set"]] - d, b, rng),
                "all-global": an.top_mask(all_decode - d, b, rng),
                "oracle": an.top_mask(d, b, rng),
            }
            for name, mask in masks.items():
                values.setdefault((r["set"], b, name), []).append(an.recall(mask, d))
    return {k: float(np.mean(v)) for k, v in values.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "prompts")
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 32])
    args = parser.parse_args()
    meta, requests, num_experts = load(args.run, args.prompts)

    # Check against report.md before anything else.
    reported = report_numbers(args.run / "report.md")
    mine = reproduce(requests, num_experts)
    check = []
    for (name, b, column), value in sorted(mine.items()):
        if column in ("set-global", "oracle", "prefill-count") and b in reported and name in reported[b]:
            ref = reported[b][name][column]
            check.append({"set": name, "budget": b, "column": column, "report": ref, "recomputed": round(value, 5), "diff": round(value - ref, 5)})
    worst = max(abs(c["diff"]) for c in check)
    if worst > 0.0005 + 1e-9:
        print(json.dumps([c for c in check if abs(c["diff"]) > 0.0005], indent=1))
        raise SystemExit(f"analyze.py numbers not reproduced: largest difference {worst:.4f}")

    pick, evaluate = kl.split(requests)
    sets = kl.set_names(requests)
    for r in requests:
        r["prefill_share"] = shares(r["prefill"])
        r["decode_share"] = shares(r["decode"])
    pick_sum = {n: sum(r["decode_share"] for r in pick if r["set"] == n) for n in sets}
    pick_n = {n: sum(r["set"] == n for r in pick) for n in sets}
    set_share = {n: pick_sum[n] / pick_n[n] for n in sets}  # = kl_eval.usage(pick of n) / its size

    # 1. which set: nearest centroids fitted on the pick half.
    prefill_vec = {r["id"]: unit(r["prefill_share"].ravel()) for r in requests}
    text_vec = {r["id"]: text_vector(r["text"]) for r in requests}
    prefill_cent = {n: unit(np.mean([prefill_vec[r["id"]] for r in pick if r["set"] == n], axis=0)) for n in sets}
    text_cent = {n: unit(np.mean([text_vec[r["id"]] for r in pick if r["set"] == n], axis=0)) for n in sets}
    guess = {r["id"]: {"prefill": nearest(prefill_vec[r["id"]], prefill_cent), "text": nearest(text_vec[r["id"]], text_cent)} for r in evaluate}
    classify = {}
    for kind in ("prefill", "text"):
        per_set = {n: [guess[r["id"]][kind] == n for r in evaluate if r["set"] == n] for n in sets}
        wrong = [(r["id"], guess[r["id"]][kind]) for r in evaluate if guess[r["id"]][kind] != r["set"]]
        classify[kind] = {"accuracy": float(np.mean([g for v in per_set.values() for g in v])),
                          "per_set": {n: float(np.mean(v)) for n, v in per_set.items()}, "wrong": wrong}

    # 2(b). lambda per set and budget on the pick half, own-set shares left one out.
    lambdas = {}
    for n in sets:
        group = [r for r in pick if r["set"] == n]
        for b in args.budgets:
            best = None
            for lam in LAMBDAS:
                cov = np.mean([coverage(top_set(blend_scores((pick_sum[n] - r["decode_share"]) / (pick_n[n] - 1), r["prefill_share"], lam), b), r["decode"])
                               for r in group if r["answer_len"] > 0])
                if best is None or cov > best[1] + 1e-12:
                    best = (lam, float(cov))
            lambdas[f"{n}@{b}"] = {"lambda": best[0], "pick_coverage": best[1]}

    # Score on the evaluated half.
    methods = ("own", "set by prefill", "set by text", "prefill", "blend", "oracle")
    per_request = {}
    for r in evaluate:
        if r["answer_len"] == 0:
            continue
        n, d = r["set"], r["decode"]
        for b in args.budgets:
            scores = {
                "own": set_share[n],
                "set by prefill": set_share[guess[r["id"]]["prefill"]],
                "set by text": set_share[guess[r["id"]]["text"]],
                "prefill": r["prefill"].astype(np.float64),
                "blend": blend_scores(set_share[n], r["prefill_share"], lambdas[f"{n}@{b}"]["lambda"]),
                "oracle": d.astype(np.float64),
            }
            for m in methods:
                per_request.setdefault((n, b, m), {})[r["id"]] = coverage(top_set(scores[m], b), d)
            swapped = (top_set(scores["blend"], b) & ~top_set(scores["own"], b)).sum(axis=-1)
            per_request.setdefault((n, b, "blend swaps"), {})[r["id"]] = float(swapped.mean())

    table = {}
    for n in sets:
        for b in args.budgets:
            own = per_request[(n, b, "own")]
            oracle = np.mean(list(per_request[(n, b, "oracle")].values()))
            for m in methods:
                v = np.array(list(per_request[(n, b, m)].values()))
                gap = oracle - np.mean(list(own.values()))
                table[f"{n}@{b}/{m}"] = {"mean": float(v.mean()), "std": float(v.std()), "n": len(v),
                                         "gap_closed": float((v.mean() - np.mean(list(own.values()))) / gap) if gap > 0 else None}
            swaps = np.array(list(per_request[(n, b, "blend swaps")].values()))
            table[f"{n}@{b}/blend swaps"] = {"mean": float(swaps.mean()), "max": float(swaps.max()), "n": len(swaps)}
    rows = []
    for b in args.budgets:
        for n in sets:
            own = per_request[(n, b, "own")]
            for m in ("set by prefill", "set by text", "prefill", "blend", "oracle"):
                ids = list(own)
                diff = np.array([per_request[(n, b, m)][i] - own[i] for i in ids])
                rows.append({"set": n, "budget": b, "method": m, "diff": float(diff.mean()), "p": w2.sign_flip_p(diff) if np.any(diff) else 1.0,
                             "better": int((diff > 1e-12).sum()), "worse": int((diff < -1e-12).sum())})
    for row, p in zip(rows, w2.holm([row["p"] for row in rows])):
        row["p_holm"] = p

    args.out.mkdir(parents=True, exist_ok=True)
    result = {"run": str(args.run), "model": meta.get("model"), "num_experts": num_experts, "budgets": args.budgets,
              "pick": [r["id"] for r in pick], "evaluate": [r["id"] for r in evaluate], "check_against_report": check,
              "classify": classify, "lambdas": lambdas, "coverage": table, "paired": rows}
    (args.out / "results.json").write_text(json.dumps(result, indent=1))

    lines = [f"# E4 estimate: masks chosen from the prompt, `{args.run.name}`", "",
             "Generated by `scripts/e4_estimate.py`. Coverage = share of the answer's expert choices in the hot set, mean over the",
             "evaluated half of each set (kl_eval.py split); masks, centroids and lambda fitted on the pick half. No model.", "",
             f"Check: analyze.py's set-global, oracle and prefill-count recomputed from the traces match `report.md` "
             f"(largest difference {worst:.4f}, {len(check)} cells).", "",
             "## Which set: nearest centroid", "",
             "| features | accuracy | " + " | ".join(sets) + " |", "|---|---|" + "---|" * len(sets)]
    for kind, label in (("prefill", "prefill routing"), ("text", "prompt text, char 3-grams")):
        c = classify[kind]
        lines.append(f"| {label} | {c['accuracy']:.3f} | " + " | ".join(f"{c['per_set'][n]:.2f}" for n in sets) + " |")
    for kind in ("prefill", "text"):
        if classify[kind]["wrong"]:
            lines.append("")
            lines.append(f"Misclassified by {kind}: " + ", ".join(f"{i} → {g}" for i, g in classify[kind]["wrong"]))
    for b in args.budgets:
        lines += ["", f"## Coverage at {b} of {num_experts} experts per layer (random {b / num_experts:.1%})", "",
                  "| set | n | own | set by prefill | set by text | prefill | blend (λ) | oracle | gap closed by blend | blend: experts swapped per layer |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n in sets:
            t = lambda m: table[f"{n}@{b}/{m}"]
            gap = t("blend")["gap_closed"]
            lines.append(f"| {n} | {t('own')['n']} | {t('own')['mean']:.3f} | {t('set by prefill')['mean']:.3f} | {t('set by text')['mean']:.3f} | "
                         f"{t('prefill')['mean']:.3f} | {t('blend')['mean']:.3f} ({lambdas[f'{n}@{b}']['lambda']:g}) | {t('oracle')['mean']:.3f} | "
                         f"{'–' if gap is None else f'{gap:.0%}'} | {t('blend swaps')['mean']:.1f} (max {t('blend swaps')['max']:.1f}) |")
    lines += ["", "## Paired against own, per evaluated request", "",
              "diff = method − own (coverage); better/worse = requests; sign-flip p, Holm over all rows.", "",
              "| budget | set | method | diff | better | worse | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['budget']} | {row['set']} | {row['method']} | {row['diff']:+.4f} | {row['better']} | {row['worse']} | {row['p_holm']:.2g} |")
    lines += ["", "## Check against report.md (analyze.py, leave one out over requests with answers ≥ 32 tokens)", "",
              "| budget | set | column | report | recomputed |", "|---|---|---|---|---|"]
    for c in check:
        if c["budget"] in (32, 64) and c["column"] in ("set-global", "oracle"):
            lines.append(f"| {c['budget']} | {c['set']} | {c['column']} | {c['report']:.3f} | {c['recomputed']:.4f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
