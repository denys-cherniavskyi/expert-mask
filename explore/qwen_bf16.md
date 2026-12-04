+++
schema = "https://github.com/ASSERT-KTH/assert-research-agent/blob/main/schemas/exploration-log-v1.json"
mode = "exploratory"
data_seen = ["runs/2026-12-01_qwen_bf16_kl100", "runs/2026-12-01_qwen_bf16_kl100_mac", "runs/2026-12-01_qwen_bf16_tiers_kl100"]
+++

# Exploration log: the Qwen comparisons against the bf16 model (run as exploratory)

1 December 2026. The tests of `prereg/qwen_bf16.md` (H1-H5 of `prereg/kl100.md` against the bf16 reference, U1 and U2
on uniform 3 bits made from bf16), run once with `scripts/qwen_bf16_confirm.py`, unchanged, on
`runs/2026-12-01_qwen_bf16_kl100` (rented machine), `runs/2026-12-01_qwen_bf16_kl100_mac` and
`runs/2026-12-01_qwen_bf16_tiers_kl100` (Mac, against the same reference files).

Why exploratory and not confirmatory: the registration was written before any of its data existed, but its third
amendment, which moved H3-H5 to the Mac when the rented hours ran short, was made after the per-workload means of the
H1, H2, U1 and U2 variants had been printed in the run's log and seen. `osaudit run --prereg` refuses a registration
amended after data was seen (study/amended), so the tests are run here as exploration: same statistic, same
predictions, same alpha and Holm over the same 35 tests, but the paper labels the result exploratory.
