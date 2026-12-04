+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/prereg-v1.json"
mode = "confirmatory"
hypothesis = """On OLMoE-1B-7B-0125-Instruct, with the bf16 model as the reference: (C1, C2) oQ3e and oQ2.5e calibrated on
a workload's 25 picking requests, the requests our own mask of that workload is picked on (scripts/oq_calibrate.py),
drift less from the bf16 model on that workload than the same oQ level with oMLX's built-in calibration. At equal
total memory, which drifts less, no direction predicted: (C3, C4) oQ3e and oQ2.5e with the built-in calibration against
our mask of all five workloads at 40 and 16 of 64 experts hot; (C5, C6) oQ3e and oQ2.5e calibrated on the workload
against our own mask of that workload at 40 and 16 hot; (C7) oQ level 2.5 at the memory of uniform 3 bits against our
own mask at 32 hot."""
null = "For each pair and workload, the per-request difference of KL to the bf16 model is symmetric around zero."
statistic = """KL(bf16 || variant) per answer token on the bf16 model's top-128 tokens plus a rest bucket
(scripts/kl_eval.py --reference-model allenai/OLMoE-1B-7B-0125-Instruct at revision
b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e, the reference files of runs/2026-12-01_olmoe_bf16_kl reused), per request, on
the recorded answers of the 25 evaluated requests of each of the five workloads of runs/2026-11-25_olmoe (24 on chat:
the request found in oQe's built-in calibration texts is scored but not tested, as in prereg/oq_olmoe.md); per pair
and workload the mean paired difference first - second, two-sided sign-flip permutation test (100,000 flips, seed 0,
scripts/window2_summary.py sign_flip_p); Holm over every test run, 35 when every oQ checkpoint lands at its partner's
memory, alpha 0.05 (scripts/oq_calib_confirm.py)."""
go = """C1, C2: confirmed on a workload when significant after Holm with the workload's calibration lower. C3-C7: a test
significant after Holm names the side that drifts less from the bf16 model on that workload; the paper states it."""
stop = """C1, C2 not confirmed or reversed: calibrating oQ on the workload's 25 picking requests did not make it drift less
there. C3-C7 not significant: no difference shown on that workload at 25 requests, neither side claimed."""
disaster = """Checked before any test is read (scripts/oq_calib_confirm.py): the run's reference not the bf16 model at the
pinned revision; the 4-bit source, our own masks or oQ3e and oQ2.5e with the built-in calibration scoring other KL than
in runs/2026-12-01_olmoe_bf16_kl on some request (relative difference above 1e-4: same reference files, same masks,
same checkpoints); our own masks not those of that run; a calibrated checkpoint whose calibration draws did not all
come from its workload's picking requests, or that lacks the imatrix draw (rows of 512 tokens) or the sensitivity
draw (rows of 256); a variant or a request of a tested pair missing. Then the pipeline is broken and no test is read
until it is fixed."""
experiments = ["scripts/weekend/82_oq_calib.sh", "scripts/v07c_oq_calib.sh", "scripts/oq_calibrate.py", "scripts/kl_eval.py", "scripts/checkpoint_size.py", "scripts/oq_calib_confirm.py", "scripts/window2_summary.py", "scripts/oq_linux.py"]
data = ["runs/2026-12-01_olmoe_oq_calib_kl"]
alpha = 0.05
m = 35
correction = "holm"
[[amendments]]
date = "2026-12-01"
data_seen = false
what = """Reported, not tested: oQ3e made with the replacements of scripts/oq_linux.py (oMLX's generic refit instead of its Metal kernel, no refinement), from stage 70's imatrix and target, as variant "oQ3e no-Metal", beside the oQ3e of stage 70; sized and scored like the others (scripts/v07c_oq_calib.sh). scripts/oq_linux.py added to the experiments."""
why = """v0.9 (prereg/oq_qwen.md) makes oQ on a rented Linux machine without Metal, where the refit runs oMLX's generic version, which differs from the Metal kernel in a few groups (runs/2026-12-01_oq_linux_tiny_check.txt). This shows on OLMoE what that changes. Added before stage 82 started; no data of this registration exists."""
+++

# oQ calibrated on a workload, and oQ against a mask of all workloads, on OLMoE

Registered on 1 December 2026, before any oQ checkpoint calibrated on a workload exists and before the mask of all
workloads has been scored against the bf16 model: `runs/2026-12-01_olmoe_oq_calib_kl` does not exist. The calibration
path was checked on a tiny random model only (`scripts/oq_calib_tiny_check.py`, `runs/2026-12-01_oq_calib_tiny_check.txt`):
every draw oQ made, the imatrix and the sensitivity measurement, was served from one workload's picking requests, and
the checkpoint differs from the one made with the built-in calibration.

## Why, and what has been seen

`prereg/olmoe_bf16_kl.md` (`results/olmoe_bf16_kl_confirm.json`): against the bf16 model, oQ3e drifts less than our own
mask at 40 hot on all five workloads, and our own mask at 16 hot drifts less than oQ2.5e on four. That comparison is
not symmetric: our variants are picked per workload on 25 requests of that workload, while oQ calibrates once, on its
built-in corpus of code, several languages, tool calls and reasoning. This registration makes it symmetric both ways:
one calibration for all workloads on each side (C3, C4: our mask picked on all 125 picking requests), and one per
workload on each side (C5, C6: oQ calibrated on the same 25 requests our own mask is picked on). C1 and C2 ask whether a
workload's own calibration helps oQ itself, which is the idea of this paper carried over to a stronger quantizer; it
is predicted to help, though the workload's requests hold fewer tokens than oQ's own corpus (8,838 on GSM8K to 50,868
on the agent prompts, prompt and answer, against up to 128 rows of 512 tokens). C7 adds the budget of the paper's
main comparison, the memory of uniform 3 bits.

Seen: everything in `results/oq_olmoe_confirm.json` and `results/olmoe_bf16_kl_confirm.json`, and the KL to the 4-bit
model of the mask of all workloads at 16 and 32 hot (`runs/2026-11-26_e3_kl`). Not seen: any KL of a calibrated oQ
checkpoint, of oQ at the memory of uniform 3 bits, or of the mask of all workloads against the bf16 model.

## How the calibration is replaced

`scripts/oq_calibrate.py` runs oMLX's `quantize_oq_streaming` (the code of stage 70, oMLX unchanged since) with one
function replaced for that process: `omlx.oq._load_calibration_data`, through which every calibration draw of oQ goes.
It serves the token ids the 4-bit model saw on the picking requests of one workload, prompt and answer as recorded,
in the order of the pick list, cut into rows exactly as oMLX cuts its built-in corpus (the partial last row dropped,
the same seeded subset when there are more rows than asked for). Each draw is logged with the checkpoint. Each
workload has its own imatrix cache, as oMLX keys the cache by the name of its built-in corpus.

## Equal memory

Checked by `scripts/checkpoint_size.py` before any KL of a checkpoint, within 1% of the partner's total bytes:

| variant | oQ options | partner | partner's expert bits per weight |
|---|---|---|---|
| oQ3e cal:<workload> | level 3, target 3.569, calibrated | own mask at 40 hot | 3.75 |
| oQ2.5e cal:<workload> | level 2.5, target 3.103, calibrated | own mask at 16 hot | 3.0 |
| oQ2.5e-u3 | level 2.5, target 3.569, built-in calibration (imatrix of stage 70) | own mask at 32 hot, uniform 3 bits | 3.5 |

oQ3e and oQ2.5e with the built-in calibration are the checkpoints of stage 70, sized in
`runs/2026-11-29_olmoe_oq_kl/sizes.jsonl`. A checkpoint that misses is made once more under a new name with its target
moved by the miss (target / ratio, rounded to three decimals); if that misses too, its tests are not run, they are
listed in the result, and Holm runs over the rest.

## Reported, not tested

Sizes; the KL to the bf16 model of every variant on every workload, including the mask of all workloads at 32 hot,
uniform 3 and 2 bits and the 4-bit source.
