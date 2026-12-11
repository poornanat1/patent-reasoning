# DPO: what it broke, and a pair ablation

**What this covers.** A study of the validation claims DPO got wrong that SFT got right, a bias it uncovered in the preference pairs, and a two-run ablation of the pair types designed to test it. The DPO run itself is in [dpo.md](dpo.md). The ablation is set up and has not been run: it needs about 15 hours on one A100.

**Result.**

- **DPO broke 245 validation decisions and fixed 158.** 574 were right under both models and 620 wrong under both.
- **Almost all of the net loss is allowable claims.** DPO newly rejects 99 allowable claims and stops rejecting 4. Against that, it catches 38 rejections SFT had missed.
- **The 102/103 confusion did not grow. It changed direction.** DPO turns 109 correct 102s into 103s, and fixes 75 claims where SFT had called a 103 a 102.
- **DPO now calls a claim 103 when the input holds more than one document.** For 102 claims with two or more documents in the input, the share called 103 rose from 41% to 69%. With one document it fell, from 17% to 8%.
- **The pairs carry a bias that matches.** The templated false rejection always rejects on 102. Across the train pairs, 102 is on the rejected side 207 times more often than on the chosen side, and 103 is on the chosen side 165 times more often.
- **The ablation removes pair types in two nested steps** to test this, on validation only. The rule for reading it is fixed below, before any run.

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

## Limits

- **The regression study is validation only,** and the claims read were 14, chosen in a fixed hash order: enough to describe the kinds of error, not to count them.
- **The bias count treats every pair alike.** Pairs differ in length and in how far apart the two sides are, so the count is a rough measure of the push on each ground.
- **The ablation removes types and does not fix the template.** A false-rejection template split between 102 and 103 is the direct repair. It would need a pair rebuild, and it is the next thing to try if the first step helps.
