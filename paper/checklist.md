# Paper checklist

The questions of the NeurIPS paper checklist (most workshops at NeurIPS, ICML and ICLR ask the same), answered for
the current draft and kept up to date with it. Answers: Yes, No, NA (does not apply), or TODO (not done yet, with
what is missing). Last updated 28 November 2026, at version v0.6 of this work (in progress).

## 1. Claims

Do the abstract and introduction state the claims accurately, with their scope?

**Yes.** The abstract and the contributions list state each claim with the model, the memory and the measure it
holds for, and the limits (4-bit reference, two models, mixed points picked on the requests they are scored on).
Every number in them is traced to a results file (`paper/numbers_report.md`, `osaudit.toml`). The pre-registered KL
test (`prereg/kl100.md`, `results/kl100_confirm.json`) confirmed every predicted comparison on 75 new requests per
workload; the one significant result against an earlier impression, the all-workload mask beating HumanEval's own, is
stated in the paper. The pre-registered accuracy test on 400 new MATH problems (`prereg/math600.md`,
`results/math600_confirm.json`) confirmed four of its five hypotheses; the one not confirmed, the MATH mask solving more
than the GSM8K mask, is stated in the paper as not shown.

## 2. Limitations

**Yes.** Section "Limitations": two models and one machine, the 4-bit reference, one prompt template per workload,
frequency as the pruning criterion, the top-128 lower bound of KL, saturated GSM8K, batching noise on code accuracy,
mixed points picked on their scored requests, slower prompt reading of the two-bank layer.

## 3. Theory, assumptions and proofs

**NA.** The paper makes no theoretical claims. One inequality is used (merging tokens into a rest bucket can only
lower KL), with its argument in Section "Setup".

## 4. Reproducibility of the experimental results

**Yes.** `scripts/reproduce.sh` lists every step in the order it ran, written from the scripts that ran it
(`scripts/make_reproduce.py`); model revisions, decoding (greedy), prompt sets and the split into picking and evaluated
requests are in Section "Setup" and in each run's `meta.json`; `requirements-lock.txt` pins the environment.

## 5. Open access to data and code

**TODO (at v1.0).** Code (Apache-2.0) and data (CC-BY-4.0) are built for release by `scripts/export_release.py` and
checked by `scripts/release_check.py`; nothing is public before v1.0. `README.md` says how to install, run, reproduce
and check the numbers. MATH problems appear by id only (`paper/sources.md`). The links go here once published.

## 6. Experimental setting and details

**Yes.** Section "Setup" (models, workloads, recording, variants, measures) and the sections of each experiment;
exact command lines in `scripts/reproduce.sh`, settings of each run in its `meta.json`.

## 7. Statistical significance

**Yes.** The unit is the request (KL) or the problem (accuracy). KL: paired differences, 95% bootstrap intervals over
requests, two-sided sign-flip permutation tests. Accuracy: Wilson intervals per variant, exact McNemar tests on pairs
(one-sided against 4 bits). Holm correction within each table. The power of the McNemar test at 300 GSM8K problems is
computed (`scripts/power_check.py`). The v0.5 tests are pre-registered before their data (`prereg/`), and so are the
comparisons with oQe on OLMoE (`prereg/oq_olmoe.md`, at equal total memory) and the mask tests on Inkling 2 Mini
(`prereg/inkling.md`).

## 8. Compute resources

**Yes.** Paragraph "Compute" in Section "Setup": one Apple M1 Pro with 32 GB, MLX, and one rented NVIDIA H200 NVL
(MLX's CUDA backend) for the parts of Qwen3-30B-A3B that need its BF16 weights; the recorded times add up to 79.6 and
6.4 hours, a lower bound (`runs/compute_time.md`, `scripts/compute_time.py`).

## 9. Code of ethics

**Yes.** Open models and datasets under their licenses; no human subjects, no personal data collected.

## 10. Broader impacts

**Yes.** Paragraph "Broader impact" at the end of Section "Limitations": cheaper local use of open models on one side;
on the other, compression changes behaviour, which the paper measures as drift and benchmark accuracy only, not as
safety-related behaviour.

## 11. Safeguards

**NA.** No new model or scraped dataset is released; the released data are expert-choice records, masks and scores of
existing open models on existing open prompt sets.

## 12. Licenses for existing assets

**Yes.** Paragraph "Licenses" in Section "Setup" and `paper/sources.md`: every model, dataset and program with its
license as read from Hugging Face and GitHub; MATH by problem id only; MBPP attributed (CC-BY-4.0).

## 13. New assets

**Yes** (published at v1.0). The dataset card, `DATASET_CARD.md` (the dataset's `README.md`), documents how the
records, masks and scores were made, every file and field, the sources of the prompt sets with their licenses and
attribution, what is left out (MATH texts) and the limitations. Its numbers are audited with the paper's.

## 14. Crowdsourcing and research with human subjects

**NA.**

## 15. IRB approvals

**NA.**

## 16. Declaration of LLM usage

**Yes.** Section "Use of AI tools" at the end of the paper, wording confirmed by the authors on 28 November 2026:
"An AI assistant was used to write code, run and log the experiments, and draft text. Every number of the paper is traced to a results file, every claim about another work was checked against that work, and the tests of the final runs were pre-registered."
