# DPO preference pairs: the refined pipeline

> **Update.** A manual audit of these pairs changed three rules: which passage a swapped citation may use, how the "partially supported" pairs are built, and which ground errors count. The pair counts by type below are from before those changes. See [preference_audit.md](preference_audit.md). The train model-error pairs have since been built: the final counts are in [dpo.md](dpo.md).

**What this covers.** The changes to how DPO preference pairs are built, now that there is an SFT model to start from. The seed set ([splits_and_preferences.md](splits_and_preferences.md)) paired each target with templated corruptions. This version ties the chosen side to what SFT trained on, adds pairs built from the SFT model's own mistakes, and cuts the set to a fixed budget aimed at the errors measured in [held_out.md](held_out.md).

**Result.**

- **The chosen side is now the SFT target.** Examples SFT excluded give no pairs. One exception remains: a rejection mapped on some limitations but not all, as the honest side of `overconfident_support`. Rejections with no mapped limitation give nothing, which removes 4,550 train examples (71% of the old `overconfident_support` pairs).
- **New pair types use the SFT model's own wrong outputs.** On validation, the greedy outputs give 781 such pairs. The commonest is a 102 called a 103 (152), then a 103 called a 102 (108), then a 101 or 112 left off a multi-ground rejection.
- **Pairs are cut to a budget of 4,100 for train and 410 for validation,** with the largest share going to the model's own errors. Before, there were 34,735 train pairs, 60% of them two citation types.
- **Every pair fits the SFT sequence limit.** It is counted with the Qwen3 tokenizer, rendered as DPO training will see it. This drops 1,559 train and 178 validation pairs.
- **Train is not finished.** Its model-error pairs need samples from the SFT model on train, about 3 hours on one A100 (`scripts/run_dpo_negatives.sh`). Until then, train has the 2,400 programmatic pairs.

Pipelines:

- `scripts/build_preferences.py` (pairs in `data/processed/preferences/`, summary in [preferences_summary.json](../results/preferences_summary.json))
- `scripts/run_dpo_negatives.sh` on the GPU, then rerun the build
- `patent_reasoning.train.dpo_records` turns a pair into the prompt, chosen and rejected text DPO trains on.

## The chosen side

The seed set used each example's raw target as the chosen output. That disagreed with SFT in three ways.

- **Allowable claims.** Most have no examiner explanation, so the raw target had a null explanation. SFT trains them with an empty one. The chosen side now matches SFT exactly, so DPO doesn't spend its signal on a format SFT never produced.
- **Rejections without an explanation.** SFT drops them. The seed set paired them anyway.
- **Rejections with nothing mapped.** In 4,550 train examples, an art rejection maps none of the claim's limitations to a passage. That can mean the examiner cited no paragraphs for the claim, or that extraction missed the citations. With no way to tell the two apart, the target is not a safe "chosen". The second dataset audit found the same thing: 18 of its 32 "partly right" train mappings were empty ([dataset_v1.md](dataset_v1.md)). These examples had supplied 4,494 of the 6,339 `overconfident_support` pairs.

What stays is 14,514 train examples that SFT trains on (or would, if they fit), plus 1,845 partly mapped rejections. The partly mapped ones are the only source of an honest "partially supported" answer, and the abstention gap is real: the SFT model marks every art rejection "supported" ([sft.md](sft.md)). They contribute only `overconfident_support` pairs, where the rejected side invents the missing mappings.

## The model's own errors

Templated rejected outputs differ from the chosen side in style as well as substance. A false allowance, for example, is a one-line template against several paragraphs of examiner reasoning. DPO can learn the style difference and nothing else. The SFT model's own wrong outputs don't have that problem: they are written the way the chosen side is, and the errors are the ones it actually makes.

A model output becomes a pair when it parses and is wrong. There are four types, in order of preference:

| Type | The model's output | Val pairs |
| --- | --- | --- |
| `model_wrong_ground` | Rejects, but on different grounds | 528 |
| `model_false_rejection` | Rejects an allowable claim | 127 |
| `model_false_allowance` | Allows a rejected claim | 123 |
| `model_outside_input` | The right decision, citing a passage not in the input | 3 |

These counts are before the length filter. Each example gives at most one model pair: a wrong decision ahead of an outside citation, then the first such sample. The SFT model rarely cites outside the input (citation existence is 0.998 on validation), so few pairs target fabricated citations directly. The programmatic `citation_corruption` and `unsupported_rejection` pairs still cover it.

Among the wrong grounds on validation:

| Gold → model | Pairs |
| --- | --- |
| 102 → 103 | 152 |
| 103 → 102 | 108 |
| 101+103 → 103, 103+112 → 103 | 27 each |
| 112 → 102 | 27 |
| 102+112 → 102 | 24 |

So these pairs target the three largest errors in the held-out evaluation: 102/103 confusion, a missed 112, and a missed 101.

**On train, the outputs are sampled.** The SFT model was trained on these examples, so its greedy outputs there are mostly right. Four samples per example at T=1 show the errors it still gives real probability to. The validation pairs use the greedy outputs, since they only measure DPO's held-out loss.

## The budget

| Type | Train quota | Val quota |
| --- | --- | --- |
| `model_wrong_ground` | 1,000 | 150 |
| `model_false_rejection` | 300 | 50 |
| `model_false_allowance` | 300 | 50 |
| `model_outside_input` | 100 | 10 |
| `overconfident_support` | 800 | none available |
| `citation_corruption` | 500 | 60 |
| `unsupported_rejection` | 500 | 60 |
| `false_rejection` | 300 | 40 |
| `false_allowance` | 300 | 40 |

- **The spec's target was about 3,000 pairs.** 4,100 keeps the model's own errors at 40% without starving the citation and abstention types.
- **The templated decision pairs stay small** (300 each), because they are the ones DPO can solve by style alone. The model pairs carry the decision signal.
- **Selection is fixed and spreads out.** Pairs are taken in a hash order. Scarcer types choose first, and an example already used is skipped while unused ones remain. The 2,400 programmatic train pairs come from 2,400 different examples.
- **False allowances are still capped at false rejections,** now after the length filter, so the decision prior stays balanced.

On validation, the 453 pairs that fit cover 14 decision combinations on the chosen side, including 112-only and 101-only claims. The programmatic types can't produce those, since they need an art rejection or an allowable claim.

## Next

- **Run `scripts/run_dpo_negatives.sh` on the GPU,** copy `train.samples.jsonl` back and rebuild. The train model-error counts and their types go into the summary.
- **Audit a sample of each type** and drop ambiguous pairs before any DPO training. Model "errors" are the main risk: some will be cases where the model is right and the label is wrong, The second dataset audit found 3.3% of evaluation decisions wrong (95% interval 1–9%, [dataset_v1.md](dataset_v1.md)).
