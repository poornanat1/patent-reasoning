# Ablations: evidence and optimization

**What this covers.** Two questions, both answered on validation (1,597 claims) so the test sets stay untouched.

1. **Evidence.** Do the models use the passages they are shown, and how much does the way passages are picked matter? Zero-shot, SFT and DPO were rerun with four changes to the passages.
2. **Optimization.** How much of the GEPA result is the search, and would it happen again? The search on the base pipeline was rerun with another seed, and its runner-up was scored.

All runs go through the vLLM server, greedy, under the grammar. The evidence runs are one call. Zero-shot scores 0.241 through the server (0.237 in process). Intervals are 95%, paired with the unchanged run.

**Result.**

- **The models read the passages.** With the passage text swapped for another application's, macro-F1 falls from 0.457 to 0.203 for SFT and from 0.241 to 0.086 for zero-shot.
- **With no passages the models cannot do the task.** Zero-shot allows every claim. The adapters reject 94% to 95% of allowable claims and call nearly everything 112.
- **How the passages are picked matters little.** BM25 alone, without the examiner's pin cites, costs SFT 0.018 and DPO nothing. Half the budget costs 0.014 to 0.026. None of these is clear of zero after correction.
- **The GEPA gain did not repeat.** A second search with another seed tried 16 rewrites and kept the seed instructions. The first search's gain (+0.042) came from one candidate, found at run 2,793 of 3,000.
- **Rerunning the same pipeline moves macro-F1 by 0.007.** The same instructions on a restarted server gave 0.258 against 0.265.

Pipelines:

- `scripts/build_evidence_ablation.py` (the ablated validation sets)
- `scripts/run_ablations.sh` on the GPU (2 h 48 min on one A100)
- `scripts/benchmark.py` with `--key` (scores and paired intervals)
- `docs/results/ablations.json`

## Evidence

Every experiment shows a claim up to 16 passages and 2,500 tokens from the documents cited in its office action: first the passages the examiner pin-cited anywhere in the action, then BM25 matches to the claim. The four changes:

| Condition | What the model sees | Passages per claim | Examiner's pin-cited passages shown |
| --- | --- | --- | --- |
| Full | The standard selection | 14.0 | 71% |
| BM25 only | Passages picked by BM25 alone | 13.9 | 30% |
| Half budget | The standard selection at 8 passages and 1,250 tokens | 7.3 | 48% |
| No passages | The cited documents by number and title only | 0 | 0% |
| Swapped text | Same documents and passage IDs, text from another application's art | 14.0 | none of the real text |

Macro-F1:

| | Zero-shot | SFT | DPO |
| --- | --- | --- | --- |
| Full | 0.241 | 0.457 | 0.435 |
| BM25 only | 0.228 | 0.439 | 0.437 |
| Half budget | 0.227 | 0.431 | 0.418 |
| No passages | 0.075 | 0.161 | 0.158 |
| Swapped text | 0.086 | 0.203 | 0.295 |

Difference from full:

| | Zero-shot | SFT | DPO |
| --- | --- | --- | --- |
| BM25 only | −0.013 (−0.024 to −0.001) | −0.018 (−0.035 to −0.001) | +0.002 (−0.015 to 0.022) |
| Half budget | −0.014 (−0.027 to −0.002) | −0.026 (−0.052 to 0.002) | −0.017 (−0.046 to 0.012) |
| No passages | −0.166 (−0.192 to −0.140) | −0.296 (−0.354 to −0.233) | −0.277 (−0.329 to −0.220) |
| Swapped text | −0.155 (−0.180 to −0.127) | −0.253 (−0.293 to −0.213) | −0.139 (−0.193 to −0.088) |

With a Holm correction over each model's pairs, only the last two rows stay below 0.05.

Whole decisions right, false rejections, false allowances:

| | Zero-shot | SFT | DPO |
| --- | --- | --- | --- |
| Full | 0.32, 0.51, 0.26 | 0.51, 0.35, 0.10 | 0.45, 0.62, 0.03 |
| BM25 only | 0.30, 0.52, 0.30 | 0.49, 0.31, 0.14 | 0.44, 0.59, 0.04 |
| Half budget | 0.30, 0.45, 0.32 | 0.47, 0.45, 0.10 | 0.42, 0.72, 0.02 |
| No passages | 0.23, 0.00, 1.00 | 0.13, 0.94, 0.03 | 0.12, 0.95, 0.01 |
| Swapped text | 0.23, 0.02, 0.97 | 0.28, 0.16, 0.70 | 0.27, 0.41, 0.32 |

### What each change does

- **BM25 only.** The model sees 30% of the passages the examiner cited instead of 71%, and loses under 0.02 macro-F1. SFT allows more rejected claims (14% against 10%). Citation precision rises (SFT 0.94 against 0.89), because every passage shown was picked for matching the claim.
- **Half budget.** Costs 2 to 4 points of whole decisions. The adapters reject more allowable claims (SFT 45% against 35%), and prompts are a third shorter (2,025 tokens against 3,121).
- **No passages.** Zero-shot allows 1,592 of 1,597 claims. SFT calls 1,486 claims 112 and DPO 1,518. Prior-art rejections almost disappear: 102 is predicted for 3 to 5 claims.
- **Swapped text.** 102 F1 falls to 0.02 to 0.04 for every model. Zero-shot allows 97% of rejected claims and SFT 70%. DPO still rejects: it moves to 112 (769 claims) and 101 (146).
- **Citations follow the text.** With swapped text, citation precision falls from 0.89 to 0.62 for SFT and from 0.91 to 0.42 for zero-shot.

So the decision comes from the passage text. The claim, the number of cited documents and their titles are not enough for any of the three.

## Optimization

Validation macro-F1 of the base model:

| | Macro-F1 | Against the seed pipeline |
| --- | --- | --- |
| One call, zero-shot prompt | 0.241 | −0.024 (−0.044 to −0.004) |
| One call, after GEPA (kept the prompt) | 0.241 | |
| Pipeline, seed instructions | 0.265 | |
| Pipeline, seed instructions, rerun | 0.258 | −0.007 (−0.019 to 0.005) |
| Pipeline, GEPA, first search (C) | 0.307 | +0.042 (0.021 to 0.063) |
| Pipeline, runner-up of the first search | 0.272 | +0.007 (−0.012 to 0.025) |
| Pipeline, GEPA, second search | 0.258 | the seed instructions, so the rerun above |

### The second search

Same settings, seed 43: other train examples to reflect on and to select on, other minibatches.

| | First search | Second search |
| --- | --- | --- |
| Program runs | 3,129 | 3,063 |
| Candidates scored on the selection set | 17 | 17 |
| Selection score, seed | 0.410 | 0.410 |
| Selection score, best | 0.419 | 0.410 (the seed) |
| Reflection calls | 101 | 91 |
| Wall time | 31 min | 40 min |
| Result | parser rewritten | no change |

- **Every rewrite in the second search scored below the seed:** 0.20 to 0.35 against 0.410.
- **One search in two improved the base pipeline.** Of the five searches in this project, two improved the selection score and one improved validation.

### Budget

- **The first search's winner was the fifteenth of 16 rewrites,** found after 2,793 runs. Before it, no candidate beat the seed on the selection set.
- **At half the budget the first search would have returned the seed,** and C would score 0.265, not 0.307.

### Selection

- **The selection score picked the right winner and separates nothing below it.** The winner (0.419) scores 0.307 on validation. The runner-up (0.403) scores 0.272 and the seed (0.410) 0.265.
- **The winner and the runner-up both rewrite only the formal check.** The winner flags 112 on 428 validation claims and 101 on 421. The runner-up flags 31 and 31, the seed 47 and 44. The gain is the choice to flag those grounds far more often.

### Structure

- **The pipeline alone is worth +0.024** over one call with the same model (0.004 to 0.044). GEPA's first search added +0.042 on top.
- **The pipeline is less repeatable than one call.** Two runs of the same instructions gave the same text for 316 of 1,597 claims and the same decision for 85%. Two runs of the one-call SFT prompt, in process and through the server, gave the same decision for 97% and macro-F1 of 0.456 and 0.457.

## Limits

- **Validation only, one run per cell.** The 0.007 between two runs of the same pipeline is the noise to read the small differences against.
- **Three one-call models.** The pipeline (C) was not rerun on the ablated evidence.
- **Swapped text keeps the document titles.** A model could notice the mismatch. None of the three says so in a way the scores show.
- **Two search seeds.** Enough to say the gain is not reliable, not to say how often it appears.
- **No stronger reflection model and no larger budget.** Both stay untried.
