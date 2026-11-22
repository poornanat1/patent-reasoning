# SFT: the oversampling ablation and the held-out evaluation

**What this covers.** This report tests one change to the SFT recipe, oversampling the 101 and 112 training targets, and selects an adapter on validation. It then reports the held-out test and OOD scores of the selected adapter. Every generation was rerun under a higher token limit (3,072, up from 1,024), so the validation numbers here differ slightly from [sft.md](sft.md).

**Result.**

- **Oversampling lifts 101 under greedy decoding, but the gain is not significant and disappears with thresholds.** Validation macro-F1 is 0.482 against 0.456 for the original adapter (paired difference +0.027, −0.011 to +0.063). With per-class thresholds the two are level, at 0.546 and 0.544 cross-validated.
- **The original adapter stays.** That follows the rule fixed before the run (below). The oversampled adapter was not scored on test or OOD.
- **On test, SFT holds its validation score.** Greedy macro-F1 is 0.463 (0.398–0.527), +0.193 over zero-shot (0.126 to 0.260). With the validation thresholds it is 0.507 (0.460–0.548).
- **On OOD (biotech and chemistry), SFT loses about 0.1 but stays far ahead of both baselines.** Greedy macro-F1 is 0.357 (0.313–0.404), +0.193 over zero-shot (0.153 to 0.238). With thresholds it is 0.440 (0.398–0.482). It allows 29% of rejected OOD claims, against 10% on test.
- **The higher token limit removes the unreadable outputs.** On validation, every output now parses, against 98.1% before. Across all three splits, one output in 4,418 fails to parse.

Pipelines:

- `scripts/run_sft_ablation.sh` (every generation in this report, on one A100)
- `scripts/score.py` and `scripts/tune_thresholds.py` (fit on val, apply to test and OOD)
- Results in [sft_held_out.json](../results/sft_held_out.json), [sft_thresholds.json](../results/sft_thresholds.json) and [sft_upweight_thresholds.json](../results/sft_upweight_thresholds.json)

## The ablation

The largest per-class gap after SFT was 101: greedy F1 0.05, with 7 predictions against 118 gold. 112 had high precision (0.90) and low recall (0.30). Both classes are rare in training: 1,059 of 14,070 records include 101, and 2,475 include 112.

The oversampled run (`configs/training/sft_upweight.yaml`) repeats every training record whose decision includes 101 or 112, giving 17,400 records. Everything else is unchanged: the same hyperparameters, seed and 1,760 steps. With the same compute, it covers the data 1.6 times rather than 2.

## Validation

| Adapter | Greedy | Majority vote | Thresholds (cross-validated) |
| --- | --- | --- | --- |
| Original | 0.456 (0.410–0.498) | 0.469 | 0.544 (0.496–0.588) |
| Oversampled | 0.482 (0.431–0.527) | 0.493 | 0.546 (0.496–0.591) |

Per class, under greedy decoding (F1, with precision / recall):

| Class | Original | Oversampled |
| --- | --- | --- |
| no_rejection | 0.653 (.66 / .65) | 0.598 (.58 / .62) |
| 102 | 0.579 (.57 / .59) | 0.607 (.59 / .62) |
| 103 | 0.566 (.53 / .61) | 0.533 (.55 / .52) |
| 112 | 0.448 (.90 / .30) | 0.434 (.59 / .34) |
| 101 | 0.032 (.29 / .02) | 0.238 (.55 / .15) |

Oversampling did what it was meant to do for 101: 33 predictions instead of 7, at higher precision. For 112, it bought a little recall with a large loss of precision, so 112 F1 fell slightly. It also moved errors toward rejection. False allowances rose from 10.0% to 13.4%, and false rejections from 35.1% to 37.9%. no_rejection and 103 both lost F1.

Thresholds already did the same work. They raise 101 to F1 0.34 for the original adapter and 0.36 for the oversampled one, and land both adapters within 0.002 of each other. So oversampling moves the model's greedy choice, not what its samples know.

### Selection

The rule was fixed before the run: choose on validation greedy macro-F1, and keep the original adapter unless the two are outside each other's 95% intervals. They are not: 0.482 lies inside the original's interval and 0.456 inside the oversampled one's. The thresholded scores, which are what would be deployed, are level. The original adapter (`checkpoints/sft/final`) is therefore the frozen SFT model.

Its thresholds were refitted on all of validation, under the new token limit: 102 0.3125, 103 0.3125, 112 0.375, 101 0.125. In-sample macro-F1 is 0.552. They were applied unchanged to test and OOD.

## Held-out test

| Qwen3-8B | Macro-F1 | False rejection | False allowance |
| --- | --- | --- | --- |
| Zero-shot | 0.270 (0.247–0.292) | 44.4% | 22.2% |
| Few-shot | 0.260 (0.235–0.283) | 37.1% | 29.4% |
| SFT, greedy | 0.463 (0.398–0.527) | 35.5% | 10.3% |
| SFT, thresholds | 0.507 (0.460–0.548) | | |

SFT beats zero-shot by +0.193 (0.126 to 0.260) and few-shot by +0.204 (0.139 to 0.265), ahead in every bootstrap resample. The thresholds add +0.044 (−0.011 to +0.090), smaller than the +0.088 cross-validated on validation, and not significant on its own.

Per-class F1 under greedy decoding is no_rejection 0.690, 102 0.512, 103 0.632, 112 0.354 and 101 0.128. The pattern matches validation, with 102 and 103 swapping places: test has fewer 102s than 103s, and the model still over-predicts 102 (486 predictions against 401 gold). The thresholds raise 101 to 0.279, as on validation. 112 recall stays low (0.24).

Citation precision is 0.889, and examiner pin recall is 0.405 (0.451 on validation).

## OOD test

The OOD split holds biotech and chemistry applications, which are not in training. 58% of its claims carry a 112, against 19% of validation, and only 18 carry a 101.

| Qwen3-8B | Macro-F1 | False rejection | False allowance |
| --- | --- | --- | --- |
| Zero-shot | 0.165 (0.135–0.189) | 53.9% | 48.8% |
| Few-shot | 0.158 (0.130–0.183) | 43.5% | 53.2% |
| SFT, greedy | 0.357 (0.313–0.404) | 39.7% | 29.4% |
| SFT, thresholds | 0.440 (0.398–0.482) | | |

SFT's lead over the baselines is as large as in distribution: +0.193 over zero-shot (0.153 to 0.238) and +0.200 over few-shot (0.162 to 0.240). The baselines also drop on OOD, so the domain is harder for the base model, not only for the adapter.

The errors change with the domain:

- **Over-allowance.** The model predicts no_rejection 423 times against 232 gold, so precision is 0.33.
- **Too many 102s, too few 103s.** It predicts 102 335 times against 126 gold, and 103 119 times against 218. That is the reverse of validation, where the commonest error was calling a 102 a 103.
- **112 is the strongest class.** F1 is 0.569 at precision 0.89, and thresholds raise it to 0.626. Recall is still 0.42 of 690.
- **101 is never right.** Six predictions, none correct. With 18 gold, its F1 is noisy, but it counts as a fifth of the macro average.

The thresholds help more here than on test (+0.083, 0.049 to 0.116), mostly through 103 (0.374 to 0.634) and 112.

## What this means for DPO

- **Use the original adapter and its thresholds as the reference.** Both DPO and the prompt-optimization arm should report greedy and thresholded scores against them.
- **The open errors are the same on every split:** 102/103 confusion, low 112 recall, and 101. On OOD, add over-allowance. The seed preference pairs ([splits_and_preferences.md](splits_and_preferences.md)) target citations and the allow/reject choice, not which ground applies. Pairs for the ground errors should come from the SFT model's own wrong outputs, which these generations now provide.
- **Reweighting the data is not the lever.** It shifts the greedy choice, which thresholds can also do, without improving what the model can tell apart.
