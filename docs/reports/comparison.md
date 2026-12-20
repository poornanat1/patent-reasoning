# Prompt optimization against fine-tuning

**What this covers.** The GEPA-optimized pipeline on frozen Qwen3-8B (experiment C, [gepa.md](gepa.md)) against the fine-tuned adapters with their fixed prompt: QLoRA SFT ([sft.md](sft.md)) and SFT then DPO ([dpo.md](dpo.md)). Same claims, same decoding, same scoring. Validation 1,597 claims, test 1,627, OOD 1,194.

**Result.**

- **Fine-tuning wins on every split.** SFT beats the optimized pipeline by 0.149 macro-F1 on validation, 0.153 on test and 0.106 on OOD. DPO beats it by 0.131, 0.106 and 0.148.
- **Prompt optimization closes about a third of the gap** between zero-shot and SFT on validation (0.237 → 0.307 → 0.456), a fifth on test and under half on OOD.
- **The pipeline gets fewer whole decisions right than zero-shot:** 25% of validation claims against 31%. Its macro-F1 gain comes from the two rare grounds, not from more correct claims. SFT gets 51% right.
- **It allows twice as many rejected claims as SFT** (22% against 10% on validation) and rejects more allowable ones (58% against 35%).
- **Its citations are as precise as SFT's** (0.92 against 0.89 on validation). It agrees with the examiner's own citations less often (0.27 against 0.45).
- **The two approaches are not complementary.** The pipeline is right where SFT is wrong on 7% of validation claims. SFT is right where the pipeline is wrong on 33%.
- **The pipeline costs more to run:** 5,234 prompt tokens and 3 calls per claim, against 3,121 and 1 call for the adapters.

Pipelines:

- `scripts/compare_variants.py` (every variant and every pair, on all three splits)
- `docs/results/comparison.json`

## Macro-F1

| Qwen3-8B | Validation | Test | OOD |
| --- | --- | --- | --- |
| Zero-shot | 0.237 | 0.270 | 0.165 |
| Few-shot | 0.250 | 0.260 | 0.158 |
| **Pipeline with GEPA (C)** | **0.307** | **0.310** | **0.252** |
| QLoRA SFT | 0.456 | 0.463 | 0.357 |
| SFT then DPO | 0.437 | 0.417 | 0.400 |
| SFT, with decision thresholds | 0.544 | 0.507 | 0.440 |
| DPO, with decision thresholds | 0.509 | 0.482 | 0.418 |

Paired differences, with 95% intervals:

| | Validation | Test | OOD |
| --- | --- | --- | --- |
| SFT − C | +0.149 (0.100 to 0.198) | +0.153 (0.084 to 0.220) | +0.106 (0.066 to 0.152) |
| DPO − C | +0.131 (0.084 to 0.179) | +0.106 (0.057 to 0.159) | +0.148 (0.098 to 0.203) |
| C − zero-shot | +0.069 (0.041 to 0.098) | +0.040 (0.012 to 0.065) | +0.087 (0.062 to 0.113) |

Every interval is clear of zero.

## Decisions

| Validation | Whole decision right | False rejections | False allowances |
| --- | --- | --- | --- |
| Zero-shot | 0.31 | 0.51 | 0.26 |
| Pipeline with GEPA (C) | 0.25 | 0.58 | 0.22 |
| SFT | 0.51 | 0.35 | 0.10 |
| DPO | 0.46 | 0.61 | 0.03 |

| Test | Whole decision right | False rejections | False allowances |
| --- | --- | --- | --- |
| Zero-shot | 0.39 | 0.44 | 0.22 |
| Pipeline with GEPA (C) | 0.31 | 0.51 | 0.19 |
| SFT | 0.56 | 0.36 | 0.10 |
| DPO | 0.46 | 0.69 | 0.04 |

| OOD | Whole decision right | False rejections | False allowances |
| --- | --- | --- | --- |
| Zero-shot | 0.16 | 0.54 | 0.49 |
| Pipeline with GEPA (C) | 0.13 | 0.63 | 0.36 |
| SFT | 0.44 | 0.40 | 0.29 |
| DPO | 0.51 | 0.81 | 0.05 |

F1 per class, validation:

| | Allowable | 102 | 103 | 112 | 101 |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.41 | 0.38 | 0.40 | 0.00 | 0.00 |
| Pipeline with GEPA (C) | 0.39 | 0.37 | 0.35 | 0.28 | 0.15 |
| SFT | 0.65 | 0.58 | 0.57 | 0.45 | 0.03 |
| DPO | 0.52 | 0.52 | 0.59 | 0.47 | 0.09 |

- **Fine-tuning improves every class but 101.** Prompt optimization improves only 112 and 101, and the prior-art classes get slightly worse.
- **101 is the one class where the pipeline leads SFT on validation** (0.15 against 0.03). On test they are level (0.13), and DPO leads (0.19).
- **The pipeline over-predicts the rare grounds:** 421 claims flagged 101 on validation when 118 have it. SFT flags 7.

## Citations

| Validation | Citation precision | Agreement with the examiner's citations | "Supported" overclaimed |
| --- | --- | --- | --- |
| Zero-shot | 0.914 | 0.37 | 0.010 |
| Pipeline with GEPA (C) | 0.920 | 0.27 | 0.009 |
| SFT | 0.890 | 0.45 | 0.004 |
| DPO | 0.871 | 0.47 | 0.008 |

- **Precision is the same story on test** (C 0.903, SFT 0.889) **and reverses on OOD** (C 0.857, SFT 0.933).
- **The pipeline cites less of what the examiner cited** on every split (0.27 to 0.31, against 0.41 to 0.45 for SFT).

## Do they make different mistakes?

Share of claims whose whole decision is right:

| C and SFT | Validation | Test | OOD |
| --- | --- | --- | --- |
| Both right | 0.19 | 0.22 | 0.08 |
| Only SFT | 0.33 | 0.34 | 0.36 |
| Only C | 0.07 | 0.09 | 0.05 |
| Either | 0.58 | 0.65 | 0.49 |

- **A perfect chooser between the two would add 5 to 9 points to SFT.** SFT and DPO together cover more: 61% on validation and 66% on test.
- **The two rarely agree:** they give the same decision on 33% of validation claims.

## Cost per claim

| Validation | Model calls | Prompt tokens | Completion tokens |
| --- | --- | --- | --- |
| Zero-shot, SFT | 1 | 3,121 | 278, 238 |
| DPO | 1 | 3,121 | 382 |
| Few-shot | 1 | 8,927 | 228 |
| Pipeline with GEPA (C) | 3 | 5,234 | 551 |

Training and search costs are in [efficiency.md](efficiency.md).

## Limits

- **One prompt-optimization setup.** The reflection model is the 8B model itself, with a budget of 3,000 program runs. A stronger reflection model or a larger budget was not tried.
- **Thresholded scores exist only for the adapters.** They need sampled outputs, which were not generated for the pipeline.
- **The hybrid is separate.** GEPA on the DPO adapter is in [hybrid.md](hybrid.md).
