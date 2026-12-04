# Claims about other works

This file records how each statement that the paper (`paper/main.tex`) makes about another work was checked against
that work. The cited papers were read on 27 November 2026 in their arXiv versions; the version read is given in each
heading. The paper's current text was compared with these records on 28 November 2026. Citation keys are those of
`paper/refs.bib`; how the bibliography and the licenses were checked is in `paper/sources.md`.

Each bullet gives the paper's section and a few words that identify its sentence, then where the cited work supports
it (section, table, equation, appendix), then a note where one is needed. The cited works are paraphrased, not quoted.
Numbers of other works are theirs; where a number is our own computation from their formula, the bullet says so.
Where the check found the draft wording imprecise or wrong, the sentence was rewritten, and the bullet says so.
Every sentence below is supported in its current wording unless it is listed under "Open" at the end. Works are in
the order of their first citation in the paper.

## NAEE — lu2024not (arXiv 2402.14800v2)

- Introduction, "calibrated on samples of the workload or domain" (with EASY-EP, PreMoE and REAP) → calibration on
  128 sequences of 2048 tokens from C4 or from the MATH training split (Sec. 4.1, 4.2); Table 7: stable on C4 from 1
  to 256 sequences. Rewritten after the check: the draft said "a few examples", which fits EASY-EP and PreMoE but not
  NAEE or REAP.
- Related Work, "searches expert subsets of Mixtral on C4 or MATH calibration text and finds MATH calibration better
  for GSM8K" → Mixtral 8x7B (8 experts per layer), search over expert subsets; Table 3: on GSM8K at r = 6, 51.25 with
  MATH calibration against 41.02 with C4. Note: only an own (MATH) against a general (C4) mask; no other-domain or
  mixed mask.
- Related Work, "All four find routing frequency alone a weak criterion" → Table 2: selection by frequency is the
  worst, on average below random selection (r = 6: 60.77 against 63.04).

## EASY-EP — dong2025domainspecific (arXiv 2504.06792v2)

- Introduction, "calibrated on samples of the workload or domain" → 25 instances per domain (Sec. 5.1);
  DeepSeek-R1 and DeepSeek-V3-0324, keeping 64 or 128 of 256 experts per layer.
- Related Work, "scores experts on 25 demonstrations with the model's own answers" → Sec. 5.1: each calibration
  instance is the input plus the model's own answer. Note: the 5-example figure in that paper is an analysis, not the
  pruning setting (top-128 sets from 5 and from 100 examples overlap by 90%, from 25 and 100 by 99%; DeepSeek-R1 on
  LiveCodeBench, Sec. 3.2, Fig. 2C); Fig. 4 (Sec. 5.3.4) shows accuracy with 1 to 25 examples.
- Related Work, "compares a domain's mask with masks of other domains and with a mixed-domain mask" → other domains:
  Table 4 (a model pruned for math, coding or science is worse outside its domain); mixed: Eq. 4 and the "Mix" rows
  of Table 2, better than another domain's mask outside the domain and recommended for several tasks (Sec. 5.3.2).
- Related Work, "routing frequency alone a weak criterion, most clearly when half of the experts are removed" →
  Table 2: DeepSeek-R1 at 128 of 256 experts, frequency 31.59 on average against 66.55 for EASY-EP (full model
  67.20); on DeepSeek-V3 at 128 the gap is smaller (51.36 against 54.12).

## PreMoE — pei2025premoe (arXiv 2505.17639v4)

- Introduction, "calibrated on samples of the workload or domain" → 200 to 800 samples per domain by default
  (Sec. 4.1).
- Related Work, "compiles domain specialists and a mixed generalist" → Table 2 (specialists and a mixed generalist);
  Table 6 (specialists outside their domain); Table D.6 (one mask against a set of profiles).
- Related Work, "5--10 calibration samples per domain nearly suffice" → App. C.7.
- Related Work, "routing frequency alone a weak criterion", and Limitations, "a weak criterion for
  pruning" → Table 1: Qwen3-30B-A3B at 64 of 128 experts, frequency 54.26, PreMoE 79.92, full model 80.69. Note:
  PreMoE's text gives the loss of frequency as 32.76 points, its Table 1 gives 26.43; the paper's sentences do not
  depend on which.

## REAP — lasby2025reap (arXiv 2510.13999v3)

- Introduction, "calibrated on samples of the workload or domain" → 1024 samples packed into sequences of 2048
  tokens for models up to 110B parameters, 12,228 for larger ones (Sec. 5).
- Related Work, "calibrates on about a thousand domain-specific or general samples" → Sec. 5 as above; own domain
  against C4 in Fig. A8 and against a mix of three domains in Fig. A9. Note: no other-domain mask.
- Related Work, "routing frequency alone a weak criterion, most clearly when half of the experts are removed", and
  Limitations, "a weak criterion for pruning" → Tables 2 and 3: frequency falls sharply at 50% pruning; at 25% on
  Qwen3-30B-A3B it is level with REAP (code: 0.553 against 0.551).
- Related Work, "Half the Experts and REAP compare pruning with quantization at equal memory" → App. E, Table A5, a
  preliminary experiment on Qwen3-30B-A3B with EvalPlus.
- Squeeze versus Drop, "matches the low-bit regime of REAP (App. E)" → App. E, Table A5: below 4 bits, pruning half
  of the experts and quantizing the rest to 4 bits is much better than all experts at 2 bits; at 4 bits, AWQ on all
  128 experts is better than pruning 50% at 16 bits. Note: their measure is code accuracy, ours KL. Rewritten after
  the check: the draft claimed plain agreement, but both works find quantization at least as good as pruning above
  the low-bit regime. See also "Open".

## DEP — koo2026dynamic (arXiv 2610.02951v1)

- Introduction, "predicts such a mask from the prompt with a small model" → Sec. 3.2: the mask comes from the
  agent's system prompt and task input in one pass of a small encoder.
- Related Work, "trains a 0.5B encoder to output a per-request pruning mask for Qwen3-30B-A3B" → Sec. 4.1: a
  Qwen2-0.5B encoder with an MLP head; main model Qwen3-30B-A3B at 50% and 25% of the experts (also
  Qwen3-Coder-30B/480B and DeepSeek-V2.5). The mask holds for the whole agent run.
- Masks per Request, "as DEP does for pruning" → Sec. 3.2, as above.

## AlphaQ — yang2026alphaq (arXiv 2606.04980v1)

- Introduction, "keeps the experts and gives the important ones more bits" → method (Sec. 3): every expert is kept,
  with 1 to 4 bits per layer projection.
- Related Work, "Bit allocation across experts from calibration statistics such as routing frequency and
  quantization error is common (see the methods compared by AlphaQ and ProQuant)" → the methods AlphaQ compares with
  (PMQ, MxMoE, GEMQ) allocate bits from frequency and sensitivity; AlphaQ's Fig. 1 and Table 2 show that allocation
  from calibration ties the model to the calibration domain.
- Related Work, "AlphaQ itself needs no calibration data and allocates bits from the heavy-tailed spectra of the
  weights" → Sec. 3: importance is the heavy-tailedness of the weight spectrum (PL_Alpha_Hill) times an estimate of
  the quantization noise; no data is used. Rewritten after the check: the draft listed AlphaQ among frequency- and
  sensitivity-based methods.

## ProQuant — chen2026proquant (arXiv 2610.30779v1)

- Introduction, "lets the allocation drop an expert (0 bits) instead of keeping it at 1 bit" → candidate widths
  {0, 2, 3} bits, where 0 removes the expert (Eq. 7 and 8); for Qwen3-30B-A3B the cap on the share of removed
  experts is lifted (rho = 1.0, App. B). Note: the authors attribute the gain to avoiding 1-bit experts rather than
  to removal as such: {0, 1, 2, 3} is not better than {1, 2, 3} (Table 3). Rewritten after the check: the draft said
  mixed precision keeps every expert and cited ProQuant for it.
- Related Work, "ProQuant divides its routing-weighted error by the activation count to remove frequency" → Eq. 6
  and Sec. 3.2: the cost of an expert is its output error under quantization, weighted by the routing weight and
  divided by the number of tokens routed to it. Fig. 4: on Qwen3-30B-A3B-Instruct-2507, the top-32 experts by mean
  routing weight agree between C4 and MATH-500 or GPQA better than the top-32 by activation count.
- Frequency, Sensitivity, or Both, "finds the opposite with C4 calibration" → Table 6 and App. D:
  Qwen3-30B-A3B-Instruct-2507, 2 bits per expert weight on average, candidates {1, 2, 3} bits, no fine-tuning,
  calibration on 128 sequences of 2048 C4 tokens (Sec. 4.1). Mean of six generation benchmarks: 47.84 with frequency
  kept in the cost (PoP*) and 61.40 with the division (PoP), the paper's 47.8 and 61.4; the division helps on five
  of six benchmarks, and on MMLU-Redux keeping frequency is better (61.98 against 58.18), where the authors suspect
  that the routing of C4 is close to that of MMLU-Redux. Note: ProQuant never uses frequency alone; it compares
  frequency times sensitivity with sensitivity alone.
- Same paragraph, "Their budget is also the memory of the expert tables" → Eq. 8: the sum of bits over all experts
  is at most B·L·E, with all experts of one size. Rewritten after the check: the draft put the difference down to the
  budget.

## EdgeMoE — yi2023edgemoe (arXiv 2308.14352v2)

Read on 2 December 2026, after a blind review asked for it.

- Related Work, "lowers to INT2 the experts whose quantization costs least on the target task's validation data,
  within a tolerated accuracy loss" → Sec. III-B: each expert is quantized alone to INT2 and the accuracy loss on a
  validation set is profiled (Fig. 7a, SAMsum); starting from the least important experts, more are lowered to INT2
  until the user's tolerable accuracy loss is reached. Note: importance is sensitivity, not frequency; their experts
  are activated about equally often (Sec. II).

## QuantMoE-Bench — li2024quantmoe (arXiv 2406.08155v2)

Read on 2 December 2026, after a blind review asked for it.

- Related Work, "gives the most used experts 4 bits and the rest 2, a small gain over random experts on Mixtral and a
  larger one on DeepSeek-MoE" → Table 2: Mixtral-8x7B, the 4 most used of 8 experts per block at 4 bits (3.03 bits),
  63.82 against 63.70 ± 0.49 for random experts; DeepSeek-MoE-16B-base, 25 most used (2.97 bits), 64.66 against
  63.83 ± 0.04; Sec. 4.3, Q1: the advantage is smaller on Mixtral, whose routing is more balanced. Calibration on
  WikiText (Sec. 4.1).

## MC-MoE — huang2025mixture (arXiv 2410.06270v2, ICLR 2025)

Read on 2 December 2026, after a blind review asked for it.

- Related Work, "allocates 1 to 3 bits per expert by integer programming over access frequency, routing weight and
  quantization loss on C4, and prunes experts per token at run time" → Sec. 3.2.1: significance from access
  frequency and routing weight on C4; Sec. 3.2.2, Eq. 4: an integer program over bit widths {1, 2, 3} with the
  F-norm loss of quantizing each expert (the abstract calls it linear programming); Sec. 3.3: Online Dynamic Pruning
  drops low-weight experts per token and protects important tokens; Sec. 4: calibration on C4, Mixtral 8x7b and
  8x22b.

## DynaExq — chu2025dynamic (arXiv 2511.15015v4)

- Introduction, "keeps the experts the router uses most at high precision and the rest at low precision under a GPU
  memory budget" → Sec. 3 and Sec. 5.1, as below.
- Related Work, "keeps hot experts at high precision and cold ones at INT4/INT2 under a memory budget, with the hot
  set updated online" → Sec. 5.1: hot experts in FP16 (INT4 for Qwen3-80B), cold ones in INT4 or INT2; for
  Qwen3-30B-A3B the pair is FP16/INT4 (caption of Fig. 3). Sec. 3: the hot set is taken from router traces and
  updated periodically with hysteresis.
- Related Work, "shows that the most used experts of Qwen3-30B-A3B differ between text, GSM8K and HumanEval" →
  Fig. 2: in layer 15 of Qwen3-30B-A3B the top-10 experts on WikiText, GSM8K and HumanEval do not overlap at all.

## OLMoE — olmoe (arXiv 2409.02060v2)

- Introduction, "OLMoE-1B-7B (64 experts per layer)" → Table 10: 64 experts per layer, 8 active, 16 layers. Note:
  the paper describes version 0924; we use 0125-Instruct, a later release described in App. I of the OLMoE paper.

## Qwen3 — yang2025qwen3 (arXiv 2505.09388)

- Introduction, "Qwen3-30B-A3B (128 experts per layer)" → not covered by the check; see "Not yet checked".

## Super Experts — su2025unveiling (arXiv 2507.23279v3)

- Introduction (contribution 2), "the super experts of Qwen3-30B-A3B", and Squeeze versus Drop, "three super experts
  that the model breaks without" → Tables 2, 6, 7 and 10: layer 1 expert 68, layer 2 expert 92, layer 3 expert 82,
  numbered from zero (Table 8 numbers the layers 0 to 47; the heat maps of Fig. 5 run over layers 0 to 47 and experts
  0 to 127). The same three for the base model, the original release, Instruct-2507 and Thinking-2507 (App. K,
  Table 10); we use Instruct-2507. Without them the mean of five benchmarks falls from 69.37 to 4.02, WikiText-2
  perplexity rises from 8.70 to 59.86 and answers loop, while removing three random other experts changes almost
  nothing (Tables 5 and 6); the set does not depend on the data (App. D). Note: all 48 layers of Qwen3-30B-A3B are
  MoE layers (REAP, Table 1), so the decoder layer index equals the MoE layer index; the experts our scripts keep
  (`--keep 1:68 2:92 3:82` in `scripts/kl_eval.py`, zero-based) match.

## Chen et al. — chen2022taskspecific (arXiv 2206.00277v2)

- Related Work, "prune experts for one downstream task while fine-tuning a Switch Transformer, progressively dropping
  those with the lowest accumulated gate score until one expert per MoE layer remains" → Sec. 4: Switch Transformer
  base with 32 experts in each of two MoE layers; fine-tuning is split into windows, and at the end of each the
  experts with the lowest accumulated normalized router score are dropped, down to one expert per layer by the middle
  of training. Note: this sentence was added after the check.
- Same sentence, "keeps most of the gain of the full MoE on GLUE and SQuAD" → abstract: the single-expert model keeps
  99.3% of the gain of the MoE on six task types (GLUE, SQuAD 2.0) with inference twice as fast.
- Same sentence, "gate scores select better experts than routing counts" → Fig. 3: selection by router score is
  better than selection by the number of routed tokens.

## DuoRate — duorate (arXiv 2610.13328v1)

- Related Work, "stores all experts at one rate and calibrates per-workload read rates" → Sec. 3.2: every expert is
  stored at one rate (4.2704 bits per weight); the read table is computed per workload from that workload's own
  requests, without labels.
- Frequency, Sensitivity, or Both, "scores the damage of an expert at a lower precision by its squared weight error,
  weighted on the input side ... and on the output side by a decision-sensitivity weight; we use the input side only"
  → Eq. 4: two factors, the energy of the inputs and an output-channel weight (sensitivity to flipped decisions, from
  one backward pass). Our code sets the output weight to 1 (`expert_mask/sensitivity.py`), which DuoRate describes as
  the activation-weighted error of earlier methods. Rewritten after the check: the draft named the input factor only.

## DyMoE — huang2026dymoe (arXiv 2603.19172v1)

- Related Work, "decides at run time which routed experts are critical, keeps them at 4 bits and runs the others at
  2 bits or skips them" → Sec. 5: modes 4/2 (others at 2 bits) and 4/0 (others skipped); Sec. 4.2 and 4.3: importance
  is decided at run time, in prefill by the number of heavy tokens (by attention) routed to an expert, in decoding by
  the router weight, with the share of critical experts varying with depth along a cosine. Note: skipping drops a
  routed but non-critical expert for one token; it does not remove the expert from the model. Rewritten after the
  check: the draft did not say that the comparison is at an equal share of critical experts rather than at equal
  memory, nor that Mixtral goes the other way.
- Same sentence, "on Qwen3-30B-A3B skipping is no worse than 2 bits on MMLU, CMMLU and GSM8K at the same share of
  critical experts" → Table 2: 4/0 is no worse than 4/2 in all six cells (r = 0.75 and 0.9); for example GSM8K at
  r = 0.75: 4/0 0.9151, 4/2 0.9090, Int4 0.8908. Accuracy from the LM Evaluation Harness; RTX 3090 with a software
  memory limit of 12 to 24 GB.
- Same sentence, "skipping moves fewer bytes, so the memory is not equal" → follows from the modes: at the same share
  r, 4/0 loads fewer bytes than 4/2.
- Same sentence, "while on Mixtral-8x7B 2 bits are better" → Mixtral-8x7B results: CMMLU at r = 0.75, 0.494 with
  2 bits against 0.482 when skipping (table not recorded by the check).

## Half the Experts — jha2026half (arXiv 2607.16721v1)

- Related Work, "Half the Experts and REAP compare pruning with quantization at equal memory" → Table 5:
  Qwen3.6-35B-A3B on HumanEval+ and MBPP+, every model quantized with an importance matrix.
- Squeeze versus Drop, "matches the low-bit regime of ... Half the Experts, where a pruned model at 4--5 bits beats
  or matches the full model quantized to 2 bits" → Table 5: pruning half of the experts wins only below 3 bits (the
  pruned model at Q5 against the full model at 2 bits on HumanEval+).
- Same sentence, "quantizing the full model to 3--4 bits is at least as good as pruning" → Table 5: where 3 bits or
  more fit, quantizing the full model is no worse than pruning, and significantly better on MBPP+.

## HOBBIT — tang2024hobbit (arXiv 2411.01433v2)

- Related Work, "HOBBIT, which loads a separate low-precision copy of a less important expert on a cache miss" →
  Sec. 3.2: on a cache miss, a less important expert is loaded at low precision, decided per token by the router
  weight; Sec. 3.4 and Fig. 12: separate caches for the high- and low-precision copies. MatMoE's comparison also
  describes HOBBIT as loading a separate copy. Rewritten after the check: the draft counted HOBBIT among the nested
  formats.

## MatMoE — wei2026matmoe (arXiv 2611.01704v1)

- Related Work, "nested formats whose low-precision weights are a prefix of the high-precision ones" → nested bit
  planes, with the precision of each expert chosen per token by a threshold on its routing weight (section not
  recorded by the check).

## DPA-MoE — kim2026dpa (arXiv 2610.21378v1)

- Related Work, "nested formats whose low-precision weights are a prefix of the high-precision ones" → prefix chunks
  of a SharedScale AnyBCQ format, allocated from router weights and offline residuals (section not recorded by the
  check).

## PagedMoE — pagedmoe (arXiv 2611.03173v1)

- Related Work, "nested formats whose low-precision weights are a prefix of the high-precision ones" → the
  low-precision weights are a prefix of the high-precision ones, and the precision is decided before the read from
  SSD from routing weights and offline profiles (section not recorded by the check).

## Standing Committee — wang2026illusion (arXiv 2601.03425v2)

- Related Work, "a domain-invariant standing committee of a few experts holds much of the router weight in OLMoE and
  Qwen3-30B-A3B" → Table 5: committees of 1 to 5 experts take 30 to 44% of the routing mass in representative layers
  of OLMoE and 51 to 67% in Qwen3-30B-A3B; per layer in Qwen3-30B-A3B, 14 to 67% (Table 11). Note: their domains are
  nine groups of MMLU subjects (multiple-choice inputs) and a sample of C4, not generation by workload.

## MoE-Infinity — xue2024moe (arXiv 2401.14361v3)

- Related Work, "expert skew within a request largely disappears across many requests" → Sec. 4.2 and Fig. 2
  (Mixtral and DeepSeek-V2-Lite).
- Experts per Answer and per Workload, "This differs from MoE-Infinity, which reports strongly skewed expert reuse
  within one decoding request" → Sec. 4.1: within one request a small part of the experts is reused (under 5% are
  activated again in models with about 100 experts, 25% in Mixtral); use becomes near-uniform only across many
  requests (Sec. 4.2). They did not measure OLMoE. Rewritten after the check: the draft called our OLMoE result
  consistent with MoE-Infinity, while their finding for a single request is the opposite.

## Expert caching evaluation — zhang2026reproducible (arXiv 2608.07911v4)

- Related Work, "A single prompt template per workload can fake workload locality" → the paper's own reading of its
  result (Sec. 1, Sec. 5, Table A.1): with one instruction template per workload category, raw continuation without
  the model's chat template and only 63 recorded decoding steps, the model first repeats the template, concurrent
  requests begin their answers identically, and this shared expert use is taken for workload locality.
- Two Precisions at Equal Memory, "part of the own mask's advantage may be the template" → the same threat.
- A Harder Set, "a threat raised for expert caching by" → the same threat. Note: their mechanism relies on raw
  continuation and a short window, so it is weaker with a chat template and answers of up to 512 tokens, but the
  template stays in the input; A Harder Set tests it for GSM8K.

## DeepInfer-Mac — li2026deepinfer (arXiv 2610.36564v1)

- Related Work, "MLX systems for MoE on Apple hardware set precision per layer" → an MLX system that reads the
  experts of DeepSeek-V4.1-Flash from SSD on a 24 GB MacBook Air M4, with the bit width of the experts chosen per
  layer (2 to 4 bits, Table 4). See "Open" for the plural.

## Composable compression benchmark — benazir2026benchmarking (arXiv 2608.21693v1)

- Related Work, "llama.cpp benchmarks cover pruning and GGUF quantization on an M1 Max" → Sec. 4 and App. C:
  llama.cpp with REAP pruning, GGUF quantization and KV-cache compression, speed on an Apple M1 Max with 64 GB and on
  an H100.

## Accuracy is Not All You Need — dutta2024accuracy (arXiv 2407.09141v1)

- Related Work, "Accuracy hides answer flips" → supported (the check records the verdict, not a section).

## Quantization Hurts Reasoning? — liu2025quantization (arXiv 2504.04823v2)

- Related Work, "quantization hurts hard problems more" → losses up to four times larger on AIME than on GSM8K, and
  larger on harder levels of MATH-500 (App. B.2).
- Same sentence, "can lengthen reasoning ... but only under aggressive quantization, mostly of small models, in Liu
  et al." → abstract: quantized models do not produce longer outputs in general; outputs grow only under aggressive
  quantization (3-bit weights, W4A4KV4), mostly in small models (Sec. 4.1). Rewritten after the check: the draft
  cited both works for longer reasoning without this distinction.

## Quantization Inflates Reasoning — lian2026quantization (arXiv 2606.25519v2)

- Related Work, "quantization hurts hard problems more" → reasoning benchmarks suffer more, AIME25 most (Table 1).
- Same sentence, "can lengthen reasoning, already at 4 bits in Lian et al." → Table 2: INT4 and INT3 keep accuracy
  but raise the number of reasoning tokens, more at INT3. Models: Qwen3-4B, Phi-4, Qwen3-30B-A3B-Thinking.
- A Harder Set, "in line with quantization lengthening reasoning" → the same finding (Table 2); the check verified it
  through the Related Work sentence.

## Optimal Formats for Weight Quantisation — orr2025optimal (arXiv 2505.12988v3)

- Related Work, "KL to the reference over the top-k tokens plus a rest bucket is used by Orr et al." → App. D,
  Table 6: top-k KL with a tail class, k = 128.
- Setup (Measures), "top-128 tokens plus one bucket for the rest, as in Orr et al.; merging tokens can only lower the
  KL, so this is a lower bound" → the construction as above. Note: the lower bound is our statement, not theirs;
  merging outcomes into one class cannot increase a KL divergence. Rewritten after the check: the draft attributed
  the bound to them.

## Divergence and decision flips — felicio2026how (arXiv 2610.00694v1)

- Related Work, "KL to the reference over the top-k tokens plus a rest bucket is used by ... Felicio et al." →
  Sec. 3: the reference's top-64 tokens plus a tail. Note: their main result is that decision flips follow the total
  variation rather than KL, and the factor from KL to flips varies fourfold across models and corpora. This matters
  when KL is compared across corpora; the paper never compares KL of different workloads (Setup, Measures).

## Displacement Is Not Direction — nikolic2026displacement (arXiv 2606.19558v1)

- Related Work, "it measures how far a model moves from the reference rather than in which direction, and among
  near-baseline quantizations it does not rank task quality" → over all their quantizations KL is related to quality
  (rank correlations -0.72 and -0.86); the relation disappears only among nearly undamaged quantizations, and KL
  tracks the amount of divergence, not its sign (section not recorded by the check). Rewritten after the check: the
  draft said that KL measures displacement, not quality.
- Setup (Measures), "A lower KL means behaviour closer to the 4-bit model, not necessarily better answers" → the same
  finding.

## Statistical detection of degradation — kubler2026llms (arXiv 2602.10144v2)

- Related Work, "exact McNemar test as recommended by Kübler et al." → Sec. 3.1: an exact one-sided McNemar test,
  that is, a binomial test on the discordant pairs.
- Setup (Measures), "one-sided against 4-bit" → Sec. 3.1: the test is one-sided by design.
- Two Precisions at Equal Memory, "by the asymptotic power formula of Kübler et al. (their Eq. 11) ... about 0.3" →
  Eq. 11. Note: the value 0.3 is not in their paper; we computed it from Eq. 11 with 300 problems, a discordant share
  of 0.1, a difference of 0.02 and a one-sided alpha of 0.05, which gives a power of 0.29 (`scripts/power_check.py`).
  Rewritten after the check: the draft attributed the number to them.

## MATH — hendrycks2021measuring (arXiv 2103.03874v2)

- A Harder Set, "level-5 problems of MATH, the hardest level" → Sec. 3.1: difficulty levels 1 to 5, level 5 the
  hardest.
- Same paragraph, "the seven subjects" → Sec. 3.1.

## Launch-bound MoE inference — sakthivel2026launch (arXiv 2608.26612v2)

- Implementation and Speed in MLX, "report a similar bound for OLMoE in PyTorch on an A100, where a forward pass
  waits on about a thousand small kernel launches of the per-expert dispatch loop rather than on arithmetic" → OLMoE
  in PyTorch and Hugging Face Transformers on an A100; expert dispatch is a Python loop over the 64 experts of each of
  16 layers, about a thousand small kernel launches per pass; whole forward passes over 128 to 1024 tokens at batch
  1 to 4, where 32 times more work costs 1.55 times more time (section not recorded by the check). Note: they measure
  forward passes, not decoding steps, and say nothing about index work or about bit width and speed (INT4 appears
  only in their study of routing drift); the sentence before the citation, on decoding bound by kernel launches and
  index work, is our own measurement. Rewritten after the check: the draft attributed the whole statement to them.

## Works cited only for what is used

The following citations name a tool, dataset or statistical test that the paper uses and say nothing more about the
cited work, so there is no claim to check: mlx2023, kopf2023openassistant, chen2021evaluating, austin2021program,
cobbe2021training, jimenez2024swebench, minisweagent, yang2024sweagent, mlxlm, mcnemar1947note, wilson1927probable,
holm1979simple. Their bibliographic data and licenses: `paper/sources.md`.

## Open

None. The two points found here were fixed in the paper on 28 Nov 2026: the DeepInfer-Mac sentence now speaks of one
MLX system ("An MLX system for a large MoE on a MacBook sets expert precision per layer"), and the REAP / Half the
Experts sentence now gives each work its own bit width (4 bits for REAP, App. E, Table A5; 3 bits and more for Half
the Experts, Table 5).

## Not yet checked

- Qwen3 — yang2025qwen3 (Introduction): "Qwen3-30B-A3B (128 experts per layer)" is cited for the model, not
  checked against the Qwen3 technical report. The number itself is read from the checkpoint we run (48 MoE layers,
  128 experts, 8 per token: runs/2026-11-26_qwen/report.md), and the Super Experts paper numbers the experts 0 to 127
  (Fig. 5).
