# Prompt optimization: GEPA on the frozen base model

**What this covers.** The result of experiment C: GEPA rewriting the instructions of the three-stage pipeline on frozen Qwen3-8B, with Qwen3-8B as its own reflection model. The setup is in [gepa_setup.md](gepa_setup.md). Validation only, 1,597 claims.

**Result.**

- **Prompt optimization did not help.** The optimized pipeline scores 0.202 macro-F1, below zero-shot (0.237) and far below SFT (0.456).
- **The pipeline itself is the problem.** With its hand-written instructions it scores 0.198. Three calls do worse than one.
- **GEPA barely moved it:** +0.005 over the seed pipeline (−0.011 to 0.019).
- **GEPA found nothing better than the zero-shot prompt.** Over the one-call prompt it tried 17 rewrites and kept the original.
- **The optimized pipeline cites worse.** Citation precision fell from 0.92 to 0.75.

Pipelines:

- `scripts/run_gepa.sh` on the GPU (the whole session, 2 hours on one A100)
- `configs/prompts/gepa_base_modular.json` (the instructions GEPA chose)
- `docs/results/gepa_base.json` (scores and search statistics)

## Scores

| Qwen3-8B, frozen | Macro-F1 | Against zero-shot | False rejections | False allowances | Citation precision |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.237 | | 0.51 | 0.26 | 0.914 |
| Few-shot | 0.250 | | 0.37 | 0.32 | 0.917 |
| Pipeline, seed instructions | 0.198 | −0.040 (−0.063 to −0.016) | 0.15 | 0.59 | 0.921 |
| **Pipeline, GEPA instructions (C)** | **0.202** | −0.035 (−0.059 to −0.013) | 0.18 | 0.56 | 0.752 |
| One call, GEPA | 0.241 | the zero-shot prompt, unchanged | 0.51 | 0.26 | 0.909 |
| QLoRA SFT, for reference | 0.456 | | 0.35 | 0.10 | 0.890 |

- **The pipeline allows too much.** It finds 1,041 of 1,597 claims allowable (362 are). In 967 of those, the mapper marked no limitation as disclosed, so the analyzer had nothing to reject on.
- **No variant of the frozen model predicts 112 or 101.** Each predicts them at most once in 1,597 claims. Fine-tuning is what teaches those grounds.
- **Against SFT the gap is −0.253** (−0.299 to −0.206).
- **The server reproduces the in-process run.** The zero-shot prompt through the server scores 0.241 against 0.237, the difference being near-ties in batched decoding.

## The search

| | Pipeline | One call |
| --- | --- | --- |
| Program runs | 3,127 | 3,111 |
| Candidates scored on the selection set | 16 | 17 |
| Selection score, seed | 0.332 | 0.398 |
| Selection score, best | 0.386 | 0.398 (the seed) |
| Reflection calls | 92 | 68 |
| Task-model tokens | 10.4M | 10.4M |
| Wall time | 44 min | 39 min |

- **GEPA changed two of the three instructions.** It rewrote the parser and the mapper and left the analyzer as written.
- **The rewrites are paraphrases with generic advice added.** The parser was told to "consider the potential for prior art rejection under 35 U.S.C. § 103", though it never sees the art. The mapper was told to "consider the specific technical details".
- **The gain on the selection set did not carry over.** +0.054 on 150 train claims became +0.005 on validation.
- **The new mapper cites more and worse,** which is where the citation precision went.

## Cost per claim

| | Model calls | Prompt tokens | Completion tokens |
| --- | --- | --- | --- |
| One call | 1 | 3,121 | 277 |
| Pipeline, seed | 3 | 4,540 | 365 |
| Pipeline, GEPA | 3 | 5,051 | 586 |

The optimized pipeline costs 1.6 times the prompt tokens of one call and scores lower.

## What this means

- **For this task and this model, fine-tuning wins.** Prompt optimization with the model's own reflection gives nothing over a hand-written prompt.
- **Splitting the task hurt.** An 8B model deciding in one pass, with the art in view, does better than the same model handing notes between three calls.
- **Experiment C stays the optimized pipeline,** as fixed in advance, and goes to test and OOD with that score.

## Limits

- **The reflection model is the 8B model itself, without thinking.** A stronger one would likely write better instructions. That was excluded on purpose, to keep the comparison within one model.
- **One search per program, one seed.**
- **Validation only.** Test and OOD scores for C come with the final benchmark.
