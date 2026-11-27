# DPO preference pairs: the audit

**What this covers.** A manual review of 87 preference pairs, sampled across all nine pair types, asking one question of each: is the chosen side really the better answer? It then describes the three changes to the pair builder that the review led to. The pipeline itself is in [preferences.md](preferences.md).

**Result.**

- **74 of 87 pairs are clear. 13 are ambiguous (15%, 95% interval 9–24%), and none has the wrong side chosen.**
- **The pairs built from the SFT model's own errors are the cleanest.** 39 of 41 are clear. The target's decision was right in 40 of the 41 and incomplete in one.
- **The two programmatic citation types carried the problem.** 4 of 14 swapped citations pointed to a passage as good as the examiner's. 7 of 14 "invented support" pairs invented a citation that really does support the limitation.
- **The "partially supported" pairs asked for an output the model cannot write.** Their chosen side left limitations out of the mapping. The generation grammar only allows a mapping with every limitation or none.
- **Three rule changes remove all 13 ambiguous pairs** and keep 61 of the 74 clear ones unchanged. The quotas are still filled: 2,400 programmatic train pairs and 453 validation pairs.

Pipelines:

- `scripts/audit_preferences.py sheet` draws the sample and writes the review sheets.
- `scripts/audit_preferences.py summarize` tallies the verdicts and traces each reviewed pair into the current build.
- [Sample](../audits/preference_audit_sample.json), [verdicts](../audits/preference_audit_verdicts.jsonl) and [summary](../audits/preference_audit_summary.json)

## The review

The sample takes a fixed number of pairs of each type, in a salted hash order. The programmatic types come from train. The model-error types come from validation, where the SFT outputs exist. Each pair was read with the claim, the office action sentences that dispose of the claim, both outputs, and the passages on which the two mappings differ.

Each pair gets one verdict:

- **clear:** the chosen output is better, for the reason the pair type intends
- **ambiguous:** a careful reader couldn't say which is better
- **wrong:** the rejected output is the better one

| Type | Reviewed | Clear | Ambiguous | Cause |
| --- | --- | --- | --- | --- |
| `citation_corruption` | 14 | 10 | 4 | 3 swapped passages support the limitation as well; 1 examiner citation is itself off |
| `overconfident_support` | 14 | 7 | 7 | the invented citation supports the limitation |
| `false_rejection` | 8 | 8 | 0 | |
| `false_allowance` | 6 | 6 | 0 | |
| `unsupported_rejection` | 4 | 4 | 0 | |
| `model_wrong_ground` | 18 | 16 | 2 | "102 or, in the alternative, 103" |
| `model_false_rejection` | 10 | 10 | 0 | |
| `model_false_allowance` | 10 | 10 | 0 | |
| `model_outside_input` | 3 | 3 | 0 | |
| **All** | **87** | **74** | **13** | |

The sample is stratified by type, so the 15% overall is the rate in this sample, not in the built set. By group:

- **Model-error pairs:** 2 of 41 not clear (5%, 1–16%).
- **Programmatic decision pairs** (`false_rejection`, `false_allowance`, `unsupported_rejection`): 0 of 18 (0–18%).
- **Programmatic citation pairs:** 11 of 28 (39%, 24–58%).

## What the ambiguous pairs look like

**A swapped citation that is as good.** `citation_corruption` replaced the examiner's passage with a random other passage of the same document. A patent describes the same element in many paragraphs, so the replacement often supports the limitation too. In one pair the limitation was "determining the first rule is unable to match the data", and the replacement passage says data that "do not match a particular PD rule" cannot be evaluated. Word overlap already showed the risk: in 41% of the built pairs, the replacement held at least as many of the limitation's content words as the examiner's passage.

**An invented citation that is right.** `overconfident_support` took a rejection the examiner had mapped only in part, and built the rejected side by citing the best-matching passage for each unmapped limitation. But the examiner often did support those limitations, with a figure element ("clock generation unit 600") or a paragraph outside the input. The best-matching passage then states the same thing. In one pair it reads "the clock generation unit outputs a first clock signal and a second clock signal" against the limitation "the gate clock signal … comprises a first gate clock signal and a second gate clock signal". The 7 clear pairs were clear for an incidental reason: 5 of them cited a document that isn't a reference of the rejection.

**An alternative ground.** Two `model_wrong_ground` pairs come from one office action that rejects claims as "anticipated by or, in the alternative, obvious over" a single reference. The target has both 102 and 103. The model gave one of the two. Whether an examiner hedges this way can't be read from the claim and the art.

**Smaller findings, not acted on:**

- One `model_false_allowance` target is incomplete. The action also rejects the claim under 103, over a reference whose number is mistyped, so the target has only the 112. Rejecting is still right against allowing.
- One `false_rejection` claim is cut off by OCR ("includes creating a"). The label is right.
- In the model's wrong outputs, the explanations name inventors that appear nowhere in the input, as in [sft.md](sft.md).

## The grammar problem

The review also showed a problem that isn't about ambiguity. The generation grammar lets the model write a mapping with one entry per limitation, in order, or an empty one. The chosen side of every `overconfident_support` pair was a partly mapped target, with entries simply missing. All 800 such train pairs had a chosen side the model could never produce, and 476 had a rejected side in the same state. DPO would have pushed probability toward text the decoder forbids.

The spec already says what a mapping entry may be: the passages that disclose the limitation, "or a statement that no cited passage does". So the chosen side is now the partly mapped target with each unmapped limitation written as that statement. After the change, every chosen and rejected output in the build is one the grammar allows.

## The changes

| Type | Before | Now |
| --- | --- | --- |
| `citation_corruption` | Any uncited passage of the same document | An uncited passage holding under 10% of the limitation's content words, where the examiner's passage holds at least 10% |
| `overconfident_support` | Chosen: partly mapped, entries missing. Rejected: invented citations, status "supported" | Chosen: every limitation, unmapped ones marked "no cited passage discloses it", status "partially supported". Rejected: the same output with status "supported" |
| `model_wrong_ground` | Any different set of grounds | Not when the target is 102 and 103 over one same reference and the model gave one of the two |

- **The 10% floor is the scorer's own.** The citation precision metric counts a passage as supporting a limitation at 10% of its content words ([evaluation.md](evaluation.md)), and the dataset build drops mappings below it ([dataset_v1.md](dataset_v1.md)). So the rejected citation is now one the metric itself calls unsupported.
- **The "partially supported" pairs now differ in one field.** The rejected side claims full support while its own mapping says a limitation has no passage. That is the overclaim the scorer counts, and it is wrong by definition, so the pair can't be ambiguous.
- **What the swap loses.** The new swapped citations are easier to tell apart: many point to a heading or a background paragraph. Harder citation negatives would need a judgment of which passage truly discloses a limitation, which word overlap can't give.

Effect on the build:

| | Before | After |
| --- | --- | --- |
| `citation_corruption` available, train | 8,517 | 7,660 |
| `overconfident_support` fitting the token limit, train | 1,471 | 1,536 |
| `model_wrong_ground` available, val | 528 | 507 |
| Train pairs kept (programmatic) | 2,400 | 2,400 |
| Val pairs kept | 453 | 453 |

Of the 87 reviewed pairs, 61 are in the new build unchanged, and all 61 are clear. The other 26 were rebuilt or dropped, including all 13 ambiguous ones. In a spot check of six rebuilt pairs, the four swapped citations now land on headings and unrelated paragraphs, and the two support pairs differ only in the status.

## Limits

- **One reviewer, 87 pairs.** The intervals are wide. For the three types with no ambiguous pair, the sample only rules out rates above about 30–55% per type.
- **The rebuilt citation and support pairs were not re-reviewed** as a sample. Their construction makes the rejected side wrong by the scorer's definition, which is a weaker guarantee than a human reading.
- **Train model-error pairs don't exist yet.** They need the SFT model's samples on train ([preferences.md](preferences.md)). The review covered validation pairs from greedy outputs. Sampled train outputs may fail in other ways, so a small review of them is due once they are built.
