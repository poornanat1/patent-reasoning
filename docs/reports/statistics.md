# Statistics: intervals and paired errors

**What this covers.** How sure the benchmark's differences are ([benchmark.md](benchmark.md)), and where each pair of variants makes different mistakes. A is zero-shot, B few-shot, C the pipeline with GEPA, D QLoRA SFT, E SFT then DPO, F the hybrid (E through another serving path).

**Method.**

- **Intervals:** 95%, from 1,000 bootstrap resamples of applications. Claims of one application share an examiner and prior art, so whole applications are resampled. Every variant and pair uses the same resamples.
- **Paired differences:** both variants are scored on each resample, and the interval is of the difference.
- **p-values:** two-sided, from the same resamples, with a Holm correction over the 15 pairs of a split. The smallest value 1,000 resamples can give is 0.001, or 0.015 after correction.
- **Whole decisions:** a claim is right only if every ground matches. Pairs are compared on these with the exact McNemar test.

**Result.**

- **Three levels hold on both held-out sets:** fine-tuned (D, E) above the optimized pipeline (C) above the fixed prompts (A, B). Every difference between levels has a corrected p-value under 0.05.
- **Nothing separates the variants within a level.** B against A, E against D and F against E all have intervals that include zero, on test and on OOD.
- **D against E is undecided on macro-F1 and decided on whole decisions on test:** D gets 10 points more of them right (5 to 15).
- **C gains macro-F1 over A and loses whole decisions to it,** on every split. Both effects are clear of zero.
- **DPO trades allowable claims for 103 and 112.** On test, D is right and E wrong on 177 allowable claims. The reverse happens on 4.
- **21% of test claims are wrong in every variant.** 79% are right in at least one.

Pipelines:

- `scripts/benchmark.py`
- `docs/results/benchmark.json` (`pairs` and `agreement` in each split)

## Differences in macro-F1

Row minus column. Test:

| | A | B | C | D |
| --- | --- | --- | --- | --- |
| B | −0.011 (−0.034 to 0.014) | | | |
| C | +0.040 (0.012 to 0.065) | +0.051 (0.017 to 0.083) | | |
| D | +0.193 (0.126 to 0.260) | +0.204 (0.139 to 0.265) | +0.153 (0.084 to 0.220) | |
| E | +0.147 (0.089 to 0.201) | +0.157 (0.103 to 0.210) | +0.106 (0.057 to 0.159) | −0.046 (−0.101 to 0.005) |

OOD:

| | A | B | C | D |
| --- | --- | --- | --- | --- |
| B | −0.007 (−0.029 to 0.018) | | | |
| C | +0.087 (0.062 to 0.113) | +0.094 (0.066 to 0.121) | | |
| D | +0.193 (0.153 to 0.238) | +0.200 (0.162 to 0.240) | +0.106 (0.066 to 0.152) | |
| E | +0.235 (0.181 to 0.288) | +0.242 (0.190 to 0.296) | +0.148 (0.098 to 0.202) | +0.042 (−0.012 to 0.099) |

Corrected p-values:

| | Test | OOD |
| --- | --- | --- |
| C − A | 0.030 | 0.015 |
| Every other pair across two levels | 0.015 | 0.015 |
| B − A | 0.40 | 1.0 |
| E − D | 0.32 | 0.47 |
| F − E | 0.40 | 1.0 |

F against E: +0.005 (−0.003 to 0.014) on test, 0.000 (−0.026 to 0.027) on OOD.

## Differences in whole decisions

Share of claims with the whole decision right, row minus column. Test:

| | A | B | C | D |
| --- | --- | --- | --- | --- |
| B | −0.001 (−0.039 to 0.037) | | | |
| C | −0.081 (−0.112 to −0.052) | −0.081 (−0.118 to −0.043) | | |
| D | +0.166 (0.117 to 0.213) | +0.167 (0.110 to 0.221) | +0.247 (0.196 to 0.296) | |
| E | +0.066 (0.003 to 0.124) | +0.066 (−0.004 to 0.134) | +0.147 (0.088 to 0.207) | −0.100 (−0.151 to −0.054) |

OOD:

| | A | B | C | D |
| --- | --- | --- | --- | --- |
| B | +0.018 (−0.012 to 0.048) | | | |
| C | −0.033 (−0.053 to −0.011) | −0.051 (−0.082 to −0.019) | | |
| D | +0.276 (0.209 to 0.351) | +0.258 (0.190 to 0.329) | +0.309 (0.243 to 0.382) | |
| E | +0.343 (0.248 to 0.429) | +0.324 (0.229 to 0.416) | +0.375 (0.291 to 0.454) | +0.066 (−0.004 to 0.140) |

- **Macro-F1 and whole decisions disagree about C.** C predicts 112 and 101 where A never does, which lifts two class scores from zero. It does so on many claims that do not have those grounds, which costs whole decisions.
- **They agree about D on test.** D leads E on both measures there. On OOD neither measure separates them.

## Paired errors

Claims whose whole decision only one of the two gets right. Test, 1,627 claims:

| Pair | Both right | Only the first | Only the second | Neither | McNemar p |
| --- | --- | --- | --- | --- | --- |
| D, C | 353 | 556 | 154 | 564 | below 0.001 |
| E, C | 250 | 496 | 257 | 624 | below 0.001 |
| D, A | 452 | 457 | 187 | 531 | below 0.001 |
| C, A | 380 | 127 | 259 | 861 | below 0.001 |
| D, E | 582 | 327 | 164 | 554 | below 0.001 |
| B, A | 435 | 203 | 204 | 785 | 1.0 |
| F, E | 722 | 30 | 24 | 851 | 0.50 |

OOD, 1,194 claims:

| Pair | Both right | Only the first | Only the second | Neither | McNemar p |
| --- | --- | --- | --- | --- | --- |
| D, C | 99 | 427 | 58 | 610 | below 0.001 |
| E, C | 60 | 545 | 97 | 492 | below 0.001 |
| D, A | 122 | 404 | 74 | 594 | below 0.001 |
| C, A | 106 | 51 | 90 | 947 | 0.001 |
| D, E | 378 | 148 | 227 | 441 | below 0.001 |
| B, A | 129 | 89 | 67 | 909 | 0.09 |
| F, E | 579 | 23 | 26 | 566 | 0.78 |

McNemar treats claims as independent, which they are not. The bootstrap intervals above do not, and are the ones to rely on: on OOD the McNemar test separates D and E and the interval does not.

### Where the discordant claims are

Claims only one of the two gets right, by the claim's label. A claim with two grounds counts under both.

D against E, test:

| | Allowable | 102 | 103 | 112 | 101 |
| --- | --- | --- | --- | --- | --- |
| Only D right | 177 | 101 | 45 | 2 | 2 |
| Only E right | 4 | 50 | 95 | 15 | 3 |

D against E, OOD:

| | Allowable | 102 | 103 | 112 | 101 |
| --- | --- | --- | --- | --- | --- |
| Only D right | 99 | 31 | 10 | 8 | 0 |
| Only E right | 2 | 5 | 70 | 151 | 1 |

- **DPO loses allowable and 102 claims and wins 103 and 112 claims.** OOD is 58% 112, so the trade pays there and not on test.

D against C, test:

| | Allowable | 102 | 103 | 112 | 101 |
| --- | --- | --- | --- | --- | --- |
| Only D right | 140 | 132 | 231 | 50 | 3 |
| Only C right | 60 | 49 | 40 | 5 | 5 |

- **SFT wins in every class but 101.** C's wins are spread thin: 154 claims, no class where it leads by more than 2.

C against A, test:

| | Allowable | 102 | 103 | 112 | 101 |
| --- | --- | --- | --- | --- | --- |
| Only C right | 29 | 45 | 48 | 5 | 5 |
| Only A right | 63 | 62 | 134 | 0 | 0 |

- **C's wins on 112 and 101 are 10 claims. Its losses are on allowable, 102 and 103 claims.** Its F1 on 112 rises from 0.00 to 0.22 because it now flags 112, often on claims that have other grounds too, where the whole decision is still wrong.

## How many variants get a claim right

| Variants right, of six | Validation | Test | OOD |
| --- | --- | --- | --- |
| None | 28% | 21% | 29% |
| One or two | 22% | 22% | 29% |
| Three or four | 36% | 41% | 38% |
| Five or six | 15% | 15% | 4% |

- **A perfect chooser among the six would get 79% of test claims right** and 71% of OOD claims. The best single variant gets 56% and 51%.
- **Only 2% of OOD claims are right in all six.**
- **E and F count twice here.** They give the same decision on 92% of test claims.

## Width of the intervals

- **Macro-F1 intervals are ±0.02 to ±0.03 for the frozen model and ±0.05 to ±0.07 for the adapters.**
- **The widest is 101:** D's test F1 on it is 0.13 (0.00 to 0.38), from 95 claims. On OOD there are 18.
- **Citation precision is known to ±0.03** on test for every variant.

## Limits

- **Sampling of claims only.** One training run and one search per variant, so run-to-run variation is not in any interval.
- **1,000 resamples.** p-values cannot go below 0.001, so the corrected values floor at 0.015.
- **Label errors are not modelled.** They lower every score and blur small differences.
