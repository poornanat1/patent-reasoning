# DPO: results on validation, test and OOD

**What this covers.** Experiment E: DPO from the SFT adapter, trained on 4,052 preference pairs as set up in [dpo_setup.md](dpo_setup.md). It reports the pairs the run built, the training curve, the choice between the final and the halfway adapter, and the scores of the chosen adapter against SFT on validation, test and the out-of-distribution (OOD) set. The first GPU session ended before the OOD step, so OOD was generated in a second session from the saved adapter.

**Result.**

- **DPO did not improve on SFT on validation or test.** On test, greedy macro-F1 is 0.417 against 0.463 for SFT (paired difference −0.046, −0.101 to +0.005). With decision thresholds it is 0.482 against 0.507.
- **On OOD the picture is mixed.** Greedy macro-F1 is 0.400 against 0.357 (+0.042, −0.012 to +0.099), but with thresholds DPO is behind, 0.418 against 0.440. The OOD set is 58% 112 rejections, which the tilt toward rejecting happens to suit.
- **It made the model reject far more often, mostly as 103.** On test, false rejections rose from 36% to 69% and false allowances fell from 10% to 4%. The model calls 870 claims 103 where 549 are.
- **Recall on the rare grounds rose, but precision fell by more.** On test, 101 recall went from 0.07 to 0.20 and 112 from 0.24 to 0.33, while 112 precision dropped from 0.64 to 0.29.
- **Citations got slightly worse, not better.** Citation precision on test is 0.859 against 0.889, and the share of cited passages that don't exist rose from 0.1% to 0.5%.
- **Explanations more than doubled in length:** a mean of 156 words on test against 63 for SFT. The examiner's average on validation is 86.
- **The pair loss kept improving on train while the held-out loss stopped after one epoch.** The halfway adapter scores about the same as the final one, so the pre-registered rule keeps the final adapter.

Pipelines:

- `scripts/run_dpo.sh` on the GPU (train samples, pair rebuild, training, generation)
- `scripts/score.py` and `scripts/tune_thresholds.py` for the scores below
- Results in [dpo_held_out.json](../results/dpo_held_out.json), thresholds in [dpo_thresholds.json](../results/dpo_thresholds.json), pair counts in [preferences_summary.json](../results/preferences_summary.json)

## The pairs

The session first sampled the SFT adapter on all 20,939 train examples, four outputs each at T=1. Of those 83,756 outputs, 11,728 examples gave a model-error pair.

| Type | Available and fitting | Kept |
| --- | --- | --- |
| `model_wrong_ground` | 6,697 | 1,000 |
| `model_false_rejection` | 2,463 | 300 |
| `model_false_allowance` | 1,757 | 300 |
| `model_outside_input` | 52 | 52 |
| `overconfident_support` | 1,536 | 800 |
| `citation_corruption` | 7,372 | 500 |
| `unsupported_rejection` | 8,210 | 500 |
| `false_rejection` | 3,572 | 300 |
| `false_allowance` | 3,572 | 300 |
| **All** | | **4,052** |

- **Every quota filled except one.** The SFT model cited a passage outside the input in only 52 usable cases, against a quota of 100. The worry in the setup report, that the model would make too few errors on its own training examples, did not hold for decisions.
- **The decision prior is balanced by count.** 600 pairs have "no rejection" on the chosen side and 600 on the rejected side.

**Review of the train model-error pairs.** 24 were read before any DPO score: 10 wrong ground, 5 false rejection, 5 false allowance, 4 outside the input ([sample](../audits/preference_audit_train_model_sample.json), [verdicts](../audits/preference_audit_train_model_verdicts.jsonl)). All 24 are clear (95% interval for the rate of unclear pairs: 0–14%). In each, the chosen decision matches the office action and the rejected output is wrong in the way its type intends.

One thing the review did show: the sampled rejected outputs are sloppier than the chosen side in ways unrelated to the decision. Several name inventors that are not in the input, one lists the same reference twice, and two add a stray 101 to an art rejection. DPO can lower the loss on such pairs without learning anything about the decision.

## Training

508 steps over 2 epochs took 8 hours 25 minutes on one A100, after about 80 minutes of loading and the reference pass. The loss started at 0.6985, close to ln 2 as expected.

| Epoch | Train loss | Held-out loss | Held-out pairs ranked correctly |
| --- | --- | --- | --- |
| 0.02 | 0.70 | 0.635 | 72% |
| 0.25 | 0.33 (at 0.22) | 0.535 | 77% |
| 0.5 | 0.23 (at 0.41) | 0.555 | 76% |
| 1.0 | 0.11 | 0.525 | 77% |
| 1.5 | 0.10 (at 1.6) | 0.549 | 78% |
| 2.0 | 0.12 | 0.548 | 78% |

- **The held-out numbers barely move after the first quarter epoch.** The share of the 200 validation pairs ranked correctly goes from 72% to 77% early, and ends at 78%.
- **Train keeps improving:** about 96% of the pairs in the last logged train steps are ranked correctly.
- **The two sets are not built the same way,** which is part of the gap. Validation's model-error pairs come from greedy outputs and have no `overconfident_support` pairs. Train's come from sampled outputs.

## Choosing the adapter

Validation, 1,597 claims:

| Macro-F1 | SFT | DPO final | DPO halfway (step 256) |
| --- | --- | --- | --- |
| Greedy | 0.456 (0.410–0.498) | 0.437 (0.392–0.481) | 0.443 (0.399–0.483) |
| Majority vote of 16 samples | 0.469 | 0.449 | 0.467 |
| Thresholds, cross-validated | 0.544 (0.496–0.588) | 0.509 (0.457–0.555) | 0.517 (0.466–0.566) |

| | SFT | DPO final | DPO halfway |
| --- | --- | --- | --- |
| Citation precision | 0.890 | 0.871 | 0.868 |
| Cited passages that exist | 0.998 | 0.995 | 0.996 |

- **The halfway adapter is 0.006 above the final one on greedy macro-F1** (paired interval −0.010 to +0.022), and level on citations. That is inside the final adapter's interval, so the rule fixed in advance keeps the final adapter.
- **Neither beats SFT.** Against SFT, the final adapter is −0.018 (−0.049 to +0.016) and the halfway one −0.013 (−0.040 to +0.018) on greedy macro-F1.

## Validation and test against SFT

Test, 1,627 claims. Thresholds are fitted on validation and applied unchanged.

| Macro-F1 | SFT | DPO |
| --- | --- | --- |
| Greedy | 0.463 (0.398–0.527) | 0.417 (0.366–0.466) |
| With thresholds | 0.507 (0.460–0.548) | 0.482 (0.428–0.535) |

The greedy difference is −0.046 (−0.101 to +0.005), and DPO is ahead in 4% of bootstrap resamples. The thresholded scores were not compared with a paired test.

**By class, greedy.** Each cell is predicted count, precision, recall.

| Class | Test support | SFT | DPO |
| --- | --- | --- | --- |
| No rejection | 518 | 447, 0.75, 0.64 | 201, 0.80, 0.31 |
| 102 | 401 | 486, 0.47, 0.57 | 348, 0.51, 0.44 |
| 103 | 549 | 616, 0.60, 0.67 | 870, 0.54, 0.86 |
| 112 | 213 | 81, 0.64, 0.24 | 238, 0.29, 0.33 |
| 101 | 95 | 14, 0.50, 0.07 | 106, 0.18, 0.20 |

- **The model allows less than half as many claims as before.** When it does allow, it is right slightly more often.
- **103 absorbs the rest.** 103 recall is 0.86, at the cost of 102 recall and of allowable claims.
- **101 and 112 are predicted about as often as they occur now,** but mostly on the wrong claims. On validation the same shift is milder: 112 precision goes from 0.90 to 0.63.
- **More outputs carry two or more grounds:** 79 of 1,597 on validation, against 11 for SFT.

**The thresholds show the same shift.** A ground is accepted when its share of 16 samples passes the fitted threshold:

| Ground | SFT | DPO |
| --- | --- | --- |
| 102 | 0.31 | 0.25 |
| 103 | 0.31 | 0.81 |
| 112 | 0.38 | 0.69 |
| 101 | 0.13 | 0.25 |

The thresholds recover about as much for DPO as for SFT (+0.065 on test against +0.044), so they correct the tilt toward rejecting without putting DPO ahead.

**Faithfulness and abstention, test.**

| | SFT | DPO |
| --- | --- | --- |
| Citation precision | 0.889 | 0.859 |
| Cited passages that exist | 0.999 | 0.995 |
| Art rejections with no valid citation | 0.2% | 0.8% |
| Support overclaimed | 0.2% | 0.7% |
| Examiner's passages found (recall) | 0.405 | 0.431 |
| Outputs marked "partially supported" | 0 | 11 |
| Mean explanation length, words | 63 | 156 |

- **The citation pairs did not pay off.** 1,852 of the 4,052 pairs target citations or support (swapped citations, missing citations, overclaimed support, citations outside the input), and every citation metric except recall of the examiner's passages moved the wrong way.
- **"Partially supported" appears for the first time,** in 11 test outputs. SFT never used it. The 800 pairs aimed at it produced a real but very small change.
- **The model writes much more.** Completion tokens on test rose from 372,000 to 626,000.

## OOD

1,194 biotech and chemistry claims. Thresholds are the validation ones, applied unchanged.

| Macro-F1 | SFT | DPO |
| --- | --- | --- |
| Greedy | 0.357 (0.313–0.404) | 0.400 (0.352–0.449) |
| With thresholds | 0.440 (0.398–0.482) | 0.418 (0.371–0.466) |

The greedy difference is +0.042 (−0.012 to +0.099), with DPO ahead in 94% of bootstrap resamples.

| Class | OOD support | SFT: predicted, precision, recall | DPO |
| --- | --- | --- | --- |
| No rejection | 232 | 423, 0.33, 0.60 | 95, 0.45, 0.19 |
| 102 | 126 | 335, 0.29, 0.76 | 178, 0.31, 0.44 |
| 103 | 218 | 119, 0.53, 0.29 | 378, 0.43, 0.75 |
| 112 | 690 | 322, 0.89, 0.42 | 594, 0.77, 0.67 |
| 101 | 18 | 6, 0.00, 0.00 | 38, 0.08, 0.17 |

- **The greedy gain comes from 112.** SFT allowed 423 claims where 232 are allowable, and found 42% of the 112 rejections. DPO finds 67% of them. False allowances fall from 29% to 5%.
- **The cost is the same as on test, and larger.** DPO rejects 81% of the allowable claims, against 40% for SFT.
- **Thresholds help SFT much more than DPO here** (+0.083 against +0.018). SFT's low validation threshold for 112 (0.38) already recovers the missed 112s, and DPO's high one (0.69) takes some of its own back. So the greedy gain is a shift in the decision prior that thresholds on SFT reach more cheaply.
- **Citations are worse on OOD too.** Citation precision is 0.891 against 0.933, and 1.6% of cited passages don't exist in the input, against 0.4%.

## What probably went wrong

These are readings of the numbers above, not tested claims. One was tested afterwards: a pair ablation ([dpo_ablation.md](dpo_ablation.md)) found the errors remain when only the model-error pairs are used, at a smaller size.

- **The pairs teach "reject" more than their counts suggest.** The chosen side is a rejection in 85% of pairs. The loss sums log-probability over the whole completion, and a rejection's completion is several times longer than an allowance's (about 100 words against 25 in the pairs). The length option that damps this (`ld_alpha`) was off.
- **Longer explanations follow from the same thing.** The chosen sides average 108 words, well above the 63 the SFT model writes. Raising their likelihood raises the likelihood of long output in general.
- **Wrong-ground pairs may not carry a usable rule.** The largest type pairs a 102 against a 103 on the same claim and art, which is the distinction SFT also failed to learn from 14,500 examples. DPO came to rank the train pairs correctly (about 96%) without that carrying over to held-out pairs (78%, from 72% at the start).
- **Sampled negatives differ in quality, not only in decision,** as the review found. Part of the train loss can be won on that.

## Limits

- **The halfway adapter has no OOD score.** The rule only scores the chosen adapter there.
- **One run, one setting.** β, learning rate and the pair mix were fixed in advance and not tuned. The result says this configuration did not help. It does not say DPO cannot.
- **24 train model-error pairs were reviewed,** so the interval on their quality is wide.

## Next

- **If DPO gets a second run,** the first changes to try are the length option, fewer or shorter rejection-side pairs, and greedy rather than sampled negatives. Each is one change against this run.
- **Otherwise SFT stays the fine-tuned model** that the prompt-optimization experiments are compared with.
