# Sources of the bibliography and of the licenses

How the bibliography (`paper/refs.bib`) and the licenses paragraph of `paper/main.tex` were checked, on 28 November
2026. `scripts/check_bib.py` checks the format of `refs.bib`: the cited works only, the fields of each entry type,
no notes, arXiv ids that match their URLs. How each claim about another work was checked: `paper/claims.md`.

## Venues

A venue is given only where the arXiv abstract page states it (its Comments or Journal reference field) or where the
authors ask to be cited that way; every other work is cited as an arXiv preprint.

| key | venue | source |
|---|---|---|
| hendrycks2021measuring | NeurIPS 2021 | arxiv.org/abs/2103.03874, Comments |
| lu2024not | ACL 2024 | arxiv.org/abs/2402.14800, Comments |
| dutta2024accuracy | NeurIPS 2024 | arxiv.org/abs/2407.09141, Journal reference (a proceedings.neurips.cc page) |
| liu2025quantization | COLM 2025 | arxiv.org/abs/2504.04823, Comments |
| pei2025premoe | COLM 2026 (accepted) | arxiv.org/abs/2505.17639, Comments |
| su2025unveiling | ICLR 2026 | arxiv.org/abs/2507.23279, Comments |
| kopf2023openassistant | NeurIPS 2023, Datasets and Benchmarks | arxiv.org/abs/2304.07327, Comments |
| jimenez2024swebench | ICLR 2024 | arxiv.org/abs/2310.06770, Comments |
| yang2024sweagent | NeurIPS 2024 | the BibTeX the authors give in the README of github.com/SWE-agent/mini-swe-agent (the arXiv page names no venue) |

The arXiv page of OLMoE (2409.02060) names no venue, so it is cited as a preprint.

## Works cited for what we use

- HumanEval (2107.03374), MBPP (2108.07732), GSM8K (2110.14168), Qwen3 (2505.09388): authors and titles from their
  arXiv pages; long author lists are cut after ten names ("and others").
- MLX: the BibTeX in the README of github.com/ml-explore/mlx.
- mlx-lm and mini-swe-agent: their READMEs ask for no citation; they are cited by repository, version (mlx-lm 0.32.2,
  mini-swe-agent commit 04d809ce) and license, without a year, as none is stated.
- oMLX and Inkling 2 Mini (checked 1 December 2026): the oMLX README and the model card of
  thinkingmachines/Inkling-2-Mini ask for no citation; oMLX is cited by repository, version (0.8.4, the one
  runs/2026-11-29_inkling/meta.json records) and license, the model by its card, the oQ4e conversion we ran and its
  revision (3eea0427, from the same meta.json), without a year, as none is stated.
- oQ in the section on a calibrated quantizer (checked 1 December 2026): what oQ does is read from the oMLX source that
  built the two OLMoE checkpoints, version 0.8.4 at upstream commit 633d6cf6 (26 November 2026) plus one change to
  `omlx/model_settings.py` that does not touch quantization (the run did not record the commit; the checkout has not
  moved since 26 November): `omlx/oq.py` (`_build_quant_plan`, `_OQ_BPW_TARGETS`, `_estimate_effective_bpw`) and the
  `config.json` of the oQ3e checkpoint (experts at 3 bits; 54 matrices at 8 bits and 12 at 6, groups of 64). oQe's
  calibration texts are `omlx/oqe_calibration_data.json` (`prereg/oq_olmoe.md`).
- McNemar (1947): the publisher's page, reached through DOI 10.1007/BF02295996.
- Wilson (1927): the Crossref record of DOI 10.1080/01621459.1927.10502953.
- Holm (1979): the reference given by the English Wikipedia article "Holm–Bonferroni method" (JSTOR 4615733; no DOI);
  the author is written "Holm, S." as there.

## Quotes

One verbatim quote, "standing committee" (wang2026illusion), read in the abstract of arXiv:2601.03425v2; recorded in
`osaudit.toml` as a `[[quotes]]` entry.

## Licenses

Read through the Hugging Face API (the license field of each model or dataset card) and the GitHub license API.

| what | license | read from |
|---|---|---|
| Qwen/Qwen3-30B-A3B-Instruct-2507 and mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit | Apache-2.0 | Hugging Face |
| allenai/OLMoE-1B-7B-0125-Instruct and mlx-community/OLMoE-1B-7B-0125-Instruct-4bit | Apache-2.0 | Hugging Face |
| thinkingmachines/Inkling-2-Mini and mlx-community/Inkling-2-Mini-oQ4e-mtp | Apache-2.0 | Hugging Face, 1 December 2026 |
| OpenAssistant/oasst2 | Apache-2.0 | Hugging Face |
| openai/openai_humaneval | MIT | Hugging Face |
| google-research-datasets/mbpp | CC-BY-4.0 | Hugging Face |
| openai/gsm8k | MIT | Hugging Face |
| SWE-bench/SWE-bench_Lite | none on the dataset card | Hugging Face; the SWE-bench code (SWE-bench/SWE-bench) is MIT on GitHub |
| SWE-agent/mini-swe-agent | MIT | GitHub |
| EleutherAI/hendrycks_math | MIT | Hugging Face; hendrycks/math is MIT on GitHub; Art of Problem Solving claims copyright on the problems |
| ml-explore/mlx, ml-explore/mlx-lm | MIT | GitHub |
| jundot/omlx | Apache-2.0 | GitHub, 1 December 2026 |
| osaudit (tools/osaudit) | MIT | tools/osaudit/LICENSE |

This release: code under Apache-2.0 (`LICENSE`); records, masks and results under CC-BY-4.0. MATH appears by problem
id only, without the problem texts. MBPP is CC-BY-4.0, so the dataset card attributes it; the SWE-bench issue texts
come from each project's issue tracker.
