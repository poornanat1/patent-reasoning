# DPO: what it broke, and a pair ablation

**What this covers.** A study of the validation claims DPO got wrong that SFT got right, a bias it uncovered in the preference pairs, and a two-run ablation of the pair types that tests it. The DPO run itself is in [dpo.md](dpo.md).

**Result.**

- **DPO broke 245 validation decisions and fixed 158.** 574 were right under both models and 620 wrong under both.
- **Almost all of the net loss is allowable claims.** DPO newly rejects 99 allowable claims and stops rejecting 4. Against that, it catches 38 rejections SFT had missed.
- **The 102/103 confusion did not grow. It changed direction.** DPO turns 109 correct 102s into 103s, and fixes 75 claims where SFT had called a 103 a 102.
- **DPO now calls a claim 103 when the input holds more than one document.** For 102 claims with two or more documents in the input, the share called 103 rose from 41% to 69%. With one document it fell, from 17% to 8%.
- **The pairs carry a bias that matches.** The templated false rejection always rejects on 102. Across the train pairs, 102 is on the rejected side 207 times more often than on the chosen side, and 103 is on the chosen side 165 times more often.
- **The ablation removed pair types in two nested steps** to test this, on validation only. The rule for reading it was fixed before the runs.
- **Dropping the templated pairs changed almost nothing.** Greedy macro-F1 0.440 against 0.437 for DPO, and 102 claims with two or more documents are still called 103 66% of the time. The template bias is not the main cause of the tilt.
- **Training on the model-error pairs alone scored best of the three DPO adapters,** 0.464 greedy, and the difference from DPO is not clear: +0.026 (−0.003 to 0.054). By the rule, the DPO adapter stays and nothing new was run on test or OOD.
- **No DPO adapter beats SFT with thresholds.** Cross-validated thresholded scores: SFT 0.544, model errors only 0.520, no templates 0.517, DPO 0.509.
- **The 1,800 citation and support pairs showed no benefit.** Without them citation precision is 0.887, against 0.873 with them and 0.890 for SFT.

Pipelines:

- `scripts/run_dpo_ablation.sh` on the GPU (two trainings, validation generations)
- `configs/training/dpo_no_templates.yaml` and `dpo_model_only.yaml`
- `data.exclude_train_types` in a DPO config drops pair types from train

## What DPO broke

Validation, 1,597 claims, greedy outputs of the SFT adapter and the final DPO adapter. A decision is right when its set of grounds equals the examiner's.

| Gold → DPO, where SFT was right | Claims |
| --- | --- |
| 102 → 103 | 109 |
| Allowable → 103 | 41 |
| Allowable → 112 | 38 |
| Allowable → 102 | 14 |
| 103 → 102 | 14 |
| Other | 29 |
| **All broken** | **245** |

| Gold, where DPO is right and SFT was not | SFT said | Claims |
| --- | --- | --- |
| 103 | 102 | 75 |
| 102 | 103 | 33 |
| 112 | allowable | 18 |
| 103 | allowable | 13 |
| 102 | allowable | 6 |
| Other | | 13 |
| **All fixed** | | **158** |

**Allowable claims.** Of the 362 allowable claims, SFT rejected 127 and DPO rejects 222.

- **The new 112 rejections are boilerplate about other claims.** In the five read, the explanation rejects "claims 1-17" as indefinite, or quotes a phrase from the parent claim. Only one of the five addresses the claim's own limitation.
- **The new 103 rejections read like a real office action** on the dependent claim: "Regarding claim 20, Hommann further teaches…", with passages cited. Nothing in the text marks them as wrong.
- **An examiner's stated reasons help.** DPO rejects 34% of the 58 allowable claims whose target carries a statement of reasons, and 66% of the 304 that have none.

**102 against 103.** The number of documents in the input now largely decides it:

| Gold 102 claims | Claims | SFT calls 103 | DPO calls 103 |
| --- | --- | --- | --- |
| One document in the input | 133 | 22 (17%) | 10 (8%) |
| Two or more | 320 | 130 (41%) | 221 (69%) |

In 104 of the 109 broken 102s, DPO's 103 cites two or three references. For 320 of the 453 claims rejected on 102 alone, the input holds more documents than the one reference a 102 uses. In the five read, the explanation still argues from one reference ("Yu further teaches…") while the ground lists two.

## The bias in the pairs

For each ground, count the train pairs where it is on the chosen side and not the rejected side, minus the reverse:

| Ground | All 4,052 pairs | Without the templated decision pairs |
| --- | --- | --- |
| 102 | −207 | −56 |
| 103 | +165 | +10 |
| 112 | −14 | −35 |
| 101 | +20 | −2 |
| No rejection | 0 | 0 |

- **The cause is one template.** `false_rejection` builds its rejected side as "Claim N is anticipated by…", always a 102 over one document. Its mirror, `false_allowance`, has real rejections on the chosen side, split between 102 (149) and 103 (155). Together the two types say "102 is wrong" 300 times and "103 is right" 155 times.
- **The model-error pairs are close to balanced.** `model_wrong_ground` has 234 pairs preferring 103 over 102 and 227 the other way.
- **The balance on "no rejection" is exact by count** (600 on each side), so this bias does not explain the over-rejection. The pairs were balanced on allow against reject and not on which ground.

This fits what DPO did to 102 and 103. It is not shown to be the cause: the 103 tilt could also come from the model-error pairs or from the long 103 explanations on the chosen side.

## The ablation

Two more DPO runs from the same SFT adapter, each on a subset of the same pairs. Everything else is `configs/training/dpo.yaml`: β 0.1, learning rate 2e-5, 2 epochs, 16 pairs per step, the same 200 validation pairs for the eval loss.

| Run | Train pairs | Steps | Dropped |
| --- | --- | --- | --- |
| DPO (done) | 4,052 | 508 | |
| No templates | 3,452 | 432 | `false_rejection`, `false_allowance` |
| Model errors only | 1,652 | 208 | also `citation_corruption`, `unsupported_rejection`, `overconfident_support` |

- **The first step tests the template bias.** If 102 and 103 move back toward SFT's balance, the templated pairs caused the tilt.
- **The second step tests the citation and support pairs.** Their two sides share the decision and differ in one citation or the status. If over-rejection eases only here, those 1,800 pairs were pushing toward long rejections. If citation precision drops, they were doing their job.
- **What is not controlled:** fewer pairs means fewer updates at the same number of epochs. The halfway adapter of the DPO run (256 updates) scored the same as the final one, so the step count alone is unlikely to explain a difference.

**How it will be read.** Fixed before running:

- **Validation only.** No ablation adapter is generated on test or OOD unless it replaces the DPO adapter.
- **Main comparison:** greedy validation macro-F1 against the DPO adapter, with the paired bootstrap. Next to it: the false rejection rate, the 102 and 103 counts, citation precision, and the cross-validated thresholded score.
- **Replacing the DPO adapter:** an ablation adapter becomes the experiment E model only if its paired interval against the DPO adapter excludes zero on greedy macro-F1 and its citation precision is not lower. It is then scored once on test and OOD.
- **Either way the comparison with SFT is reported,** since SFT with thresholds (0.544) is the score to beat.

## Results of the ablation

Both runs finished: 432 and 208 updates, 7 h 11 min and 3 h 26 min on one A100. Validation, 1,597 claims, greedy unless stated. Intervals are 95% paired bootstrap.

| | SFT | DPO | No templates | Model errors only |
| --- | --- | --- | --- | --- |
| Train pairs | | 4,052 | 3,452 | 1,652 |
| Macro-F1, greedy | 0.456 | 0.437 | 0.440 | 0.464 |
| Difference from DPO | | | +0.003 (−0.022 to 0.027) | +0.026 (−0.003 to 0.054) |
| Difference from SFT | | −0.018 (−0.049 to 0.016) | −0.016 (−0.049 to 0.023) | +0.008 (−0.022 to 0.042) |
| Macro-F1, majority vote of 16 | 0.469 | 0.449 | 0.460 | 0.465 |
| Macro-F1, thresholds (cross-validated) | 0.544 | 0.509 | 0.517 | 0.520 |
| False rejection rate | 0.35 | 0.61 | 0.57 | 0.51 |
| False allowance rate | 0.10 | 0.03 | 0.04 | 0.06 |
| Predicted 102 (564 gold) | 589 | 420 | 445 | 502 |
| Predicted 103 (476 gold) | 552 | 850 | 794 | 698 |
| Citation precision | 0.890 | 0.871 | 0.873 | 0.887 |
| Explanation, mean words | 66 | 146 | 121 | 101 |

The same counts as the regression study, each against SFT:

| | DPO | No templates | Model errors only |
| --- | --- | --- | --- |
| Decisions broken | 245 | 225 | 171 |
| Decisions fixed | 158 | 151 | 140 |
| Allowable claims rejected, of 362 (SFT 127) | 222 | 208 | 186 |
| 102 claims with two or more documents called 103, of 320 (SFT 130) | 221 (69%) | 212 (66%) | 185 (58%) |
| 102 claims with one document called 103, of 133 (SFT 22) | 10 (8%) | 8 (6%) | 10 (8%) |

- **The rule: the DPO adapter is not replaced.** Neither interval against the DPO adapter excludes zero. No ablation adapter was run on test or OOD.
- **The template bias is not the main cause of the 103 tilt.** Without the templated pairs the net count on 102 falls from −207 to −56, and the model moves only from 69% to 66% on the 102 claims with several documents. Most of the tilt comes from somewhere else.
- **The model-error pairs produce the same errors on their own, at a smaller size.** With only those 1,652 pairs, 58% of the same claims are still called 103 (SFT 41%), and 186 allowable claims are rejected (SFT 127). These pairs are balanced on 102 against 103, so the count of grounds does not explain it.
- **The citation and support pairs cost accuracy and did not buy citation quality.** Adding them to the model-error pairs breaks 54 more decisions and fixes 11 more. Citation precision is higher without them (0.887 against 0.873).
- **Fewer updates do not explain the model-errors-only result by themselves.** The halfway adapter of the DPO run had 256 updates on all the pairs, close to this run's 208. It rejects 206 allowable claims and calls 208 of the 320 claims 103, the same as the full run. The two were not matched exactly, so some of the difference may still be the step count.
- **Every step away from SFT is a step down once thresholds are applied.** The three DPO adapters order the same way on every row: the fewer pairs, the closer to SFT. None reaches it with thresholds.

The held-out pair accuracy fell with the pairs removed (78%, 67%, 47%), as expected: the 200 evaluation pairs still include the dropped types.

## Limits

- **The regression study is validation only,** and the claims read were 14, chosen in a fixed hash order: enough to describe the kinds of error, not to count them.
- **The bias count treats every pair alike.** Pairs differ in length and in how far apart the two sides are, so the count is a rough measure of the push on each ground.
- **The ablation removes types and does not fix the template.** A false-rejection template split between 102 and 103 is the direct repair. The first step did not help, so that repair is unlikely to be worth a pair rebuild.
- **One seed per run.** The intervals cover the sampling of validation claims, not the run-to-run variation of training.
- **The ablation is validation only,** so the model-errors-only adapter has no test or OOD score. The DPO adapter was ahead of SFT on greedy OOD, and whether this one keeps that is not known.
- **What causes the remaining tilt is still open.** The length of the chosen sides and the unnormalised DPO loss are untested.
