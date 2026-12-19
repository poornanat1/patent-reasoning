# Prompt optimization: GEPA on the frozen base model

**What this covers.** The result of experiment C: a three-stage DSPy pipeline on frozen Qwen3-8B, with GEPA rewriting its instructions and Qwen3-8B as its own reflection model. The setup is in [gepa_setup.md](gepa_setup.md). Everything was chosen on validation (1,597 claims); test and OOD were scored once, afterwards.

**Result.**

- **The optimized pipeline scores 0.307 macro-F1,** above zero-shot (0.237) and few-shot (0.250), and below SFT (0.456).
- **The pipeline gives +0.028 and GEPA another +0.042.** Both gains are clear of zero.
- **The gain is 112 and 101.** GEPA rewrote only the formal check, and the model now predicts those two grounds, which the frozen model otherwise never does.
- **It costs false rejections:** 58% of allowable claims are rejected, against 51% for zero-shot.
- **It holds on test and OOD:** 0.310 on test and 0.252 on OOD, above zero-shot and few-shot on both, below SFT on both.
- **GEPA found no better one-call prompt.** It tried 17 rewrites of the zero-shot prompt and kept the original.
- **The first pipeline failed** (0.198). Two instruction faults caused it, both found and fixed on train examples.

Pipelines:

- `scripts/run_gepa.sh` on the GPU (about 50 minutes per search and its validation runs, one A100)
- `configs/prompts/gepa_base_modular.json` (the instructions GEPA chose)
- `docs/results/gepa_base.json` (scores and search statistics)

## Scores

| Qwen3-8B, frozen | Macro-F1 | Against zero-shot | False rejections | False allowances | Citation precision |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.237 | | 0.51 | 0.26 | 0.914 |
| Few-shot | 0.250 | | 0.37 | 0.32 | 0.917 |
| Pipeline, seed instructions | 0.265 | +0.028 (0.007 to 0.049) | 0.47 | 0.30 | 0.917 |
| **Pipeline, GEPA instructions (C)** | **0.307** | +0.069 (0.041 to 0.098) | 0.58 | 0.22 | 0.920 |
| One call, GEPA | 0.241 | the zero-shot prompt, unchanged | 0.51 | 0.26 | 0.909 |
| QLoRA SFT, for reference | 0.456 | | 0.35 | 0.10 | 0.890 |

- **Against the seed pipeline:** +0.042 (0.021 to 0.063).
- **Against few-shot:** +0.056 (0.025 to 0.089).
- **Against SFT:** −0.149 (−0.198 to −0.100). Fine-tuning is still far ahead.

F1 per class:

| | Allowable | 102 | 103 | 112 | 101 |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.41 | 0.38 | 0.40 | 0.00 | 0.00 |
| Pipeline, seed | 0.42 | 0.42 | 0.36 | 0.07 | 0.05 |
| Pipeline, GEPA | 0.39 | 0.37 | 0.35 | 0.28 | 0.15 |
| SFT | 0.65 | 0.58 | 0.57 | 0.45 | 0.03 |

- **GEPA's pipeline flags too much.** It predicts 112 for 428 claims (309 have it) and 101 for 421 (118 have it).
- **On 101 it beats SFT** (0.15 against 0.03), since SFT almost never predicts 101.

## Test and OOD

Macro-F1, with the instructions chosen on validation:

| Qwen3-8B | Test (1,627 claims) | OOD (1,194 claims) |
| --- | --- | --- |
| Zero-shot | 0.270 | 0.165 |
| Few-shot | 0.260 | 0.158 |
| **Pipeline, GEPA instructions (C)** | **0.310** | **0.252** |
| QLoRA SFT | 0.463 | 0.357 |

| C against | Test | OOD |
| --- | --- | --- |
| Zero-shot | +0.040 (0.012 to 0.065) | +0.087 (0.062 to 0.113) |
| Few-shot | +0.051 (0.017 to 0.083) | +0.094 (0.065 to 0.122) |
| SFT | −0.153 (−0.220 to −0.084) | −0.106 (−0.152 to −0.066) |

| C | False rejections | False allowances | Citation precision | 112 F1 | 101 F1 |
| --- | --- | --- | --- | --- | --- |
| Test | 0.51 | 0.19 | 0.903 | 0.22 | 0.13 |
| OOD | 0.63 | 0.36 | 0.857 | 0.42 | 0.04 |

- **The gain is again 112 and 101.** Zero-shot scores 0.00 on both, on both splits.
- **The gain is largest on OOD,** where 690 of 1,194 claims carry a 112 rejection.
- **101 is still over-flagged:** 408 predicted on test (95 have it), 344 on OOD (18 have it).
- **One test claim has no output.** The vLLM grammar rejected the model's token in the mapper call, every time. It counts as an unreadable output.

## The search

| | Pipeline | One call |
| --- | --- | --- |
| Program runs | 3,129 | 3,111 |
| Candidates scored on the selection set | 16 | 17 |
| Selection score, seed | 0.410 | 0.398 |
| Selection score, best | 0.419 | 0.398 (the seed) |
| Reflection calls | 101 | 68 |
| Wall time | 31 min | 39 min |

- **GEPA changed one of the three instructions:** the formal check. The mapper and the analyzer stayed as written.
- **The change is one added sentence** asking for "specific references to the claim text, parent claims, and any antecedent basis issues identified". It makes the check say yes far more often.
- **The selection score moved little** (+0.009) because it is a per-example mean. Macro-F1 rewards the two rare classes more.

## Cost per claim

| | Model calls | Prompt tokens | Completion tokens |
| --- | --- | --- | --- |
| One call | 1 | 3,121 | 278 |
| Pipeline, seed | 3 | 5,096 | 447 |
| Pipeline, GEPA | 3 | 5,234 | 551 |

The pipeline costs 1.7 times the prompt tokens of one call.

## The first pipeline, and the fix

The first version scored 0.198 with its seed instructions and 0.202 after GEPA, both below zero-shot. It found 1,041 of 1,597 claims allowable (362 are). The faults were found on the 350 train examples GEPA uses, not on validation:

| Fault | Evidence on 350 train claims | Fix |
| --- | --- | --- |
| The mapper, told only to map, was too strict | It marked 193 limitations disclosed. The single call marks 363 | The mapper's instruction is now the full task description, then "write only the mapping" |
| The analyzer called almost every art rejection 103 | 13 predictions of 102, against 78 in the single call | One sentence: every limitation in one document means 102 |
| The parser's notes said "no formal issues" for every claim | 350 of 350 | The parser is now a 112 and 101 check with a yes or no verdict |

On those train claims the fix took macro-F1 from 0.194 to 0.259, level with the single call (0.253).

## Limits

- **The reflection model is the 8B model itself, without thinking.** A stronger one would likely do more. That was excluded on purpose, to keep the comparison within one model.
- **The seed instructions were fixed by hand** after seeing the first pipeline fail, using train examples.
- **One search per program, one seed.**
- **Test and OOD cover C only.** The seed pipeline and the one-call GEPA prompt were run on validation only.
