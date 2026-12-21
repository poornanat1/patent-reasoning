# Patent Legal Reasoning

Can an open 8B model learn to reason like a patent examiner? And is it better to teach it by fine-tuning or by optimizing its prompt?

This project builds a benchmark from real USPTO examination records and uses it to compare two ways of improving Qwen3-8B: fine-tuning (QLoRA SFT, then DPO) and prompt optimization (DSPy + GEPA).

## The task

The model is given one patent claim and the prior art the examiner cited. It decides whether the claim is rejected, and on which ground: 102 (anticipated), 103 (obvious), 112 (indefinite) or 101 (ineligible). It then maps each limitation of the claim to the passage of prior art that discloses it, and explains its decision. The examiner's office action is never part of the input.

## Dataset

The dataset has about 25,000 claims from real office actions, split by patent family into train, validation, test and an out-of-distribution test set (biotech and chemistry). Two manual audits checked the labels.

## Results so far

Macro-F1 over the five decision classes:

| Qwen3-8B | Validation | Test | OOD test |
| --- | --- | --- | --- |
| Zero-shot | 0.237 | 0.270 | 0.165 |
| Few-shot | 0.250 | 0.260 | 0.158 |
| DSPy pipeline with GEPA | 0.307 | 0.310 | 0.252 |
| QLoRA SFT | 0.456 | 0.463 | 0.357 |
| QLoRA SFT, with decision thresholds | 0.544 | 0.507 | 0.440 |
| SFT then DPO | 0.437 | 0.417 | 0.400 |
| SFT then DPO, with decision thresholds | 0.509 | 0.482 | 0.418 |
| SFT then DPO, prompt optimized with GEPA (hybrid) | 0.435 | 0.422 | 0.400 |

Fine-tuning nearly doubles the score of the frozen model, on held-out test and on the out-of-distribution set. It cuts false allowances on test from 22% to 10%. Its main remaining errors are mixing up 102 and 103, missing 112, and 101. Oversampling the rare grounds did not help once thresholds were applied.

DPO on 4,052 preference pairs did not improve on SFT. It made the model reject far more often (false rejections on test rose from 36% to 69%), and its citations got slightly worse. On the OOD set, where most claims carry a 112 rejection, that tilt lifts the greedy score, but SFT with thresholds is still ahead.

The ranking holds on both held-out sets: fine-tuned adapters, then the optimized pipeline, then the fixed prompts. Every difference between those levels survives a correction for multiple comparisons, and nothing separates the variants within a level. 21% of test claims are wrong in every variant.

Prompt optimization helps the frozen model, and much less than fine-tuning. A three-stage DSPy pipeline, with GEPA rewriting its instructions and Qwen3-8B as its own reflection model, beats zero-shot and few-shot on validation, test and OOD by learning to predict 112 and 101, at the cost of more false rejections. GEPA found no better one-call prompt than the hand-written one. The gain is not reliable: a second search with another seed kept the seed instructions.

Prompt optimization adds nothing on top of fine-tuning. On the DPO adapter GEPA found no prompt better than the one the adapter was trained with, so the hybrid is the DPO adapter unchanged. The three-stage pipeline lowers the adapter's score from 0.437 to 0.278.

A GEPA search is about 30 times cheaper than fine-tuning (half an A100-hour against 14.4 for SFT) and buys about a third of the gain. The optimized pipeline needs three calls and 1.7 times the prompt tokens per claim, and takes 6.0 seconds a claim against 2.8 for the base prompt.

The models decide from the passages. With the passage text swapped for another application's, SFT falls from 0.457 to 0.203 on validation, and with no passages to 0.161. Picking passages by BM25 alone, without the examiner's pin cites, costs under 0.02.

The validation score with thresholds is cross-validated. On test and OOD, the thresholds were fitted on validation and applied unchanged.

## Demo

Live at https://demo-production-bd5feb9d.up.railway.app. A static frontend for reading the benchmark claim by claim: each variant's decision against the examiner's, with every citation checked against the passages the model saw.

```bash
cd demo && npm install && npm run dev
```

See [demo/README.md](demo/README.md).

## More

- [Design](docs/SPEC.md)
- [Reports](docs/README.md)
