# The hybrid: GEPA on the fine-tuned adapter

**What this covers.** The same GEPA search as on the base model ([gepa.md](gepa.md)), with the SFT then DPO adapter as the task model. Two programs were searched: the one-call prompt the adapter was trained with, and the three-stage pipeline. Frozen Qwen3-8B without the adapter is the reflection model, as before. The search read train examples only.

**Result.**

- **Prompt optimization adds nothing to the fine-tuned model.** GEPA tried 15 rewrites of the adapter's prompt and none beat the prompt it was trained with.
- **So the hybrid is the DPO adapter with its own prompt:** 0.435 macro-F1 on validation, 0.422 on test, 0.400 on OOD. These match DPO (0.437, 0.417, 0.400).
- **The pipeline hurts the adapter.** With seed instructions it scores 0.290 on validation, 0.147 below the adapter's one call. It rejects 93% of allowable claims.
- **GEPA did not repair the pipeline.** It rewrote two of the three instructions and the validation score went to 0.278.
- **The adapter does worse in the pipeline than the base model does** (0.278 against 0.307). It was trained on one format and the pipeline is another.

Pipelines:

- `scripts/run_gepa_hybrid.sh` on the GPU (about 2.5 hours on one A100)
- `configs/optim/gepa_dpo_single.yaml` and `gepa_dpo_modular.yaml`
- `configs/prompts/gepa_dpo_single.json` (unchanged from the trained prompt) and `gepa_dpo_modular.json`
- `docs/results/gepa_hybrid.json`

## Scores

Validation, 1,597 claims:

| SFT then DPO adapter | Macro-F1 | Against DPO | False rejections | False allowances | Citation precision |
| --- | --- | --- | --- | --- | --- |
| Trained prompt, in process (DPO) | 0.437 | | 0.61 | 0.03 | 0.871 |
| Trained prompt, through the server | 0.435 | −0.003 (−0.015 to 0.009) | 0.62 | 0.03 | 0.873 |
| **One call, GEPA (the hybrid)** | **0.435** | the trained prompt, unchanged | 0.62 | 0.03 | 0.873 |
| Pipeline, seed instructions | 0.290 | −0.147 (−0.191 to −0.102) | 0.93 | 0.00 | 0.872 |
| Pipeline, GEPA instructions | 0.278 | −0.159 (−0.201 to −0.116) | 0.95 | 0.00 | 0.862 |

- **GEPA's pipeline against the seed pipeline:** −0.013 (−0.032 to 0.008).
- **The pipeline finds 5 claims allowable** out of 1,597 (362 are). It flags 112 for 839 claims and 101 for 528.
- **5% of pipeline outputs are cut off** at the token limit. The one-call outputs never are.

The hybrid on the held-out sets:

| | Validation | Test | OOD |
| --- | --- | --- | --- |
| DPO, in process | 0.437 | 0.417 | 0.400 |
| Hybrid (one call, GEPA) | 0.435 | 0.422 | 0.400 |
| Difference | −0.003 (−0.015 to 0.009) | +0.005 (−0.003 to 0.014) | −0.000 (−0.026 to 0.027) |

The hybrid was chosen on validation. The pipeline form was not scored on test or OOD.

## The search

| | One call | Pipeline |
| --- | --- | --- |
| Program runs | 3,000 | 3,000 |
| Candidates scored on the selection set | 16 | 18 |
| Selection score, seed | 0.527 | 0.345 |
| Selection score, best | 0.527 (the seed) | 0.364 |
| Reflection calls | 99 | 47 |
| Wall time | 61 min | 39 min |

- **Every rewrite of the trained prompt scored lower** on the selection set: 0.27 to 0.52, against 0.527.
- **In the pipeline GEPA rewrote the formal check and the mapper.** The selection score rose by 0.019 and validation macro-F1 did not follow.

## Why

- **The adapter learned its prompt.** Every training example carried the same system message, so any other wording is new to it.
- **The pipeline is three unfamiliar tasks.** The adapter was never trained to write a mapping alone, or to decide from a mapping.

## Limits

- **One adapter.** The SFT adapter without DPO was not searched.
- **The server and in-process runs differ slightly.** They give the same text for 648 of 1,597 validation claims and macro-F1 within 0.005 on every split.
- **Same search settings as on the base model:** the 8B model as reflection model, 3,000 program runs, one seed.
- **A first run of this search is void.** The GPU machine had a DSPy version without the library the reflection model needs, so nothing was proposed. The version is now pinned and the script stops if no reflection call succeeds.
