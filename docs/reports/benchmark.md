# Final benchmark: six variants on test and OOD

**What this covers.** All six experiments on the two held-out sets: test (1,627 claims from 322 applications, same technology centers as train) and OOD (1,194 claims from 323 applications in technology centers 1600 and 1700, which train never saw). Same claims, same evidence, same decoding and same scoring for every variant. Intervals are 95%, from 1,000 resamples of applications.

**Result.**

- **QLoRA SFT (D) is the best model on test:** 0.463 macro-F1, with 56% of whole decisions right.
- **SFT then DPO (E) is the best on OOD:** 0.400 macro-F1, with 51% of whole decisions right. It gets there by rejecting: it rejects 81% of allowable OOD claims.
- **The ranking is fine-tuning, then prompt optimization, then the fixed prompts.** D and E beat C on both sets, and C beats A and B on both sets.
- **Few-shot (B) does not beat zero-shot (A)** on either set.
- **The hybrid (F) is E.** GEPA kept E's prompt, so F is the same adapter and prompt through another serving path. The two agree on 92% of test decisions.
- **Every variant cites real passages.** Citation precision is 0.85 to 0.93. Unsupported assertions stay under 5%.
- **OOD is harder for every variant.** Macro-F1 drops from test by 0.06 to 0.11 for A to D, and by 0.02 for E.

Pipelines:

- `scripts/benchmark.py` (every variant, every pair, all three splits)
- `docs/results/benchmark.json`
- Statistics and paired errors: [statistics.md](statistics.md)

## The six variants

| | Weights | Prompt | Calls per claim |
| --- | --- | --- | --- |
| A | Qwen3-8B, frozen | Zero-shot | 1 |
| B | Qwen3-8B, frozen | Five handcrafted demonstrations | 1 |
| C | Qwen3-8B, frozen | Three-stage pipeline, instructions from GEPA | 3 |
| D | QLoRA SFT | The zero-shot prompt | 1 |
| E | QLoRA SFT, then DPO | The zero-shot prompt | 1 |
| F | QLoRA SFT, then DPO | GEPA on E's prompt, which kept it unchanged | 1 |

All outputs are greedy, under a grammar, with thinking off.

## Test

| | Macro-F1 | Whole decision right | False rejections | False allowances |
| --- | --- | --- | --- | --- |
| A | 0.270 (0.247 to 0.292) | 0.39 | 0.44 | 0.22 |
| B | 0.260 (0.235 to 0.282) | 0.39 | 0.37 | 0.29 |
| C | 0.310 (0.283 to 0.337) | 0.31 | 0.51 | 0.19 |
| **D** | **0.463 (0.398 to 0.527)** | **0.56** | 0.36 | 0.10 |
| E | 0.417 (0.366 to 0.466) | 0.46 | 0.69 | 0.04 |
| F | 0.422 (0.371 to 0.469) | 0.46 | 0.68 | 0.03 |

| | Citation precision | Unsupported assertions | "Supported" overclaimed | Agreement with the examiner's citations |
| --- | --- | --- | --- | --- |
| A | 0.893 | 0.020 | 0.019 | 0.41 |
| B | 0.908 | 0.008 | 0.009 | 0.35 |
| C | 0.903 | 0.019 | 0.015 | 0.31 |
| D | 0.889 | 0.001 | 0.002 | 0.41 |
| E | 0.859 | 0.006 | 0.007 | 0.43 |
| F | 0.862 | 0.006 | 0.007 | 0.43 |

F1 per class (number of test claims with that label):

| | Allowable (518) | 102 (401) | 103 (549) | 112 (213) | 101 (95) |
| --- | --- | --- | --- | --- | --- |
| A | 0.55 | 0.37 | 0.43 | 0.00 | 0.00 |
| B | 0.56 | 0.45 | 0.27 | 0.00 | 0.02 |
| C | 0.51 | 0.36 | 0.33 | 0.22 | 0.13 |
| D | 0.69 | 0.51 | 0.63 | 0.35 | 0.13 |
| E | 0.45 | 0.47 | 0.67 | 0.31 | 0.19 |
| F | 0.46 | 0.48 | 0.66 | 0.32 | 0.19 |

## OOD

| | Macro-F1 | Whole decision right | False rejections | False allowances |
| --- | --- | --- | --- | --- |
| A | 0.165 (0.135 to 0.189) | 0.16 | 0.54 | 0.49 |
| B | 0.158 (0.130 to 0.183) | 0.18 | 0.44 | 0.53 |
| C | 0.252 (0.224 to 0.277) | 0.13 | 0.63 | 0.36 |
| D | 0.357 (0.313 to 0.404) | 0.44 | 0.40 | 0.29 |
| **E** | **0.400 (0.352 to 0.449)** | **0.51** | 0.81 | 0.05 |
| F | 0.400 (0.354 to 0.442) | 0.50 | 0.82 | 0.06 |

| | Citation precision | Unsupported assertions | "Supported" overclaimed | Agreement with the examiner's citations |
| --- | --- | --- | --- | --- |
| A | 0.847 | 0.049 | 0.074 | 0.39 |
| B | 0.894 | 0.014 | 0.016 | 0.34 |
| C | 0.857 | 0.043 | 0.060 | 0.31 |
| D | 0.933 | 0.006 | 0.007 | 0.43 |
| E | 0.891 | 0.011 | 0.009 | 0.47 |
| F | 0.888 | 0.013 | 0.009 | 0.47 |

F1 per class (number of OOD claims with that label):

| | Allowable (232) | 102 (126) | 103 (218) | 112 (690) | 101 (18) |
| --- | --- | --- | --- | --- | --- |
| A | 0.26 | 0.30 | 0.26 | 0.00 | 0.00 |
| B | 0.30 | 0.33 | 0.11 | 0.04 | 0.00 |
| C | 0.26 | 0.29 | 0.25 | 0.42 | 0.04 |
| D | 0.43 | 0.42 | 0.37 | 0.57 | 0.00 |
| E | 0.26 | 0.36 | 0.55 | 0.72 | 0.11 |
| F | 0.25 | 0.38 | 0.55 | 0.71 | 0.10 |

- **OOD is mostly 112:** 690 of 1,194 claims. With a fixed prompt the frozen model almost never predicts 112, which is why A and B score so low there.
- **E's OOD lead comes from 112 and 103.** On allowable claims it is no better than zero-shot.
- **101 has 18 OOD claims.** Its F1 there says little.

## With decision thresholds

Thresholds on 16 sampled outputs per claim, tuned on validation. They exist for the adapters only.

| | Test | OOD |
| --- | --- | --- |
| D, greedy | 0.463 | 0.357 |
| D, with thresholds | 0.507 | 0.440 |
| E, greedy | 0.417 | 0.400 |
| E, with thresholds | 0.482 | 0.418 |

**D with thresholds is the best configuration on both sets.**

## Cost

| | GPU hours to build | Prompt tokens per claim | Completion tokens per claim | Seconds per claim | Claims per minute, 64 at a time |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 3,183 | 276 | 2.8 | 163 |
| B | 0 | 8,989 | 221 | 2.5 | 108 |
| C | 0.5 | 5,279 | 549 | 6.0 | 118 |
| D | 14.4 | 3,183 | 229 | 2.2 | 145 |
| E | 28.7 | 3,183 | 385 | 3.8 | 119 |
| F | 29.7 | 3,181 | 386 | 3.8 | 119 |

Tokens are test averages. Latency and throughput were measured through the vLLM server on validation claims ([efficiency.md](efficiency.md)). Everything ran on one A100 80 GB, and no outside model was used.

## Limits

- **One training run and one search per variant.** The intervals cover the choice of test claims, not the seed.
- **The reference labels have errors.** An audit of an earlier build found the decision right in 155 of 170 examples ([dataset_v1.md](dataset_v1.md)).
- **F is not a seventh result.** It is E again, served another way. Its difference from E (+0.005 on test, 0.000 on OOD) is the noise between the two serving paths.
