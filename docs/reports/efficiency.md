# Efficiency: what each variant costs to build and to run

**What this covers.** GPU time, model calls and tokens to build each variant, and tokens, latency and throughput to run it. Everything ran on one A100 80 GB. Build costs come from the training and search logs. Running costs were measured in one session through the vLLM server, on validation claims with the completion cache off.

**Result.**

- **A GEPA search is about 30 times cheaper than fine-tuning:** half an hour against 14.4 hours for SFT, and 28.7 hours for SFT then DPO.
- **It also buys far less:** +0.069 macro-F1 over zero-shot on validation, against +0.219 for SFT.
- **DPO was the worst buy:** 14.3 more GPU hours for −0.018.
- **The optimized pipeline costs more per claim than the base prompt:** 3 calls, 1.7 times the prompt tokens, twice the latency (6.0 s against 2.8 s).
- **In batch, the pipeline and the DPO adapter run at the same speed:** 118 and 119 claims a minute. The base model with one call does 163, and the SFT adapter 145.
- **The pipeline on the adapter is the slowest and scores worst of the adapter variants:** 10.2 s a claim, 81 claims a minute.

Pipelines:

- `scripts/measure_latency.py` (latency and throughput through the server)
- `docs/results/latency.json`
- `result.json` of each search (calls and tokens), summarized in `docs/results/gepa_base.json` and `gepa_hybrid.json`

## Cost to build

| Variant | GPU hours | What they were spent on | Validation macro-F1 |
| --- | --- | --- | --- |
| Zero-shot | 0 | | 0.237 |
| Few-shot | 0 | | 0.250 |
| Pipeline with GEPA (C) | 0.5 | one search | 0.307 |
| QLoRA SFT | 14.4 | training, 1,760 steps | 0.456 |
| SFT then DPO | 28.7 | SFT, 4.6 h sampling SFT on train for pairs, 9.7 h DPO training | 0.437 |
| Hybrid (DPO, GEPA on its prompt) | 29.7 | DPO, one search | 0.435 |

- **Macro-F1 gained per GPU hour:** GEPA 0.13, SFT 0.015.
- **Decision thresholds add +0.088 to SFT with no training,** but need 16 sampled outputs per claim on top of the greedy one.

## The searches

Each search ran the program about 3,000 times on train examples.

| | Base, pipeline | Base, one call | Adapter, pipeline | Adapter, one call |
| --- | --- | --- | --- | --- |
| Program runs | 3,129 | 3,111 | 3,000 | 3,000 |
| Task-model calls sent | 4,296 | 3,086 | 3,320 | 2,753 |
| Task-model prompt tokens | 5.6 M | 9.5 M | 4.7 M | 8.7 M |
| Task-model completion tokens | 0.74 M | 0.89 M | 1.30 M | 1.03 M |
| Reflection calls | 101 | 68 | 47 | 99 |
| Reflection tokens, prompt and completion | 0.43 M, 0.04 M | 0.46 M, 0.04 M | 0.23 M, 0.02 M | 0.68 M, 0.06 M |
| Wall time | 31 min | 39 min | 39 min | 61 min |
| Result | parser rewritten | no change | parser and mapper rewritten | no change |

- **The reflection model is under 10% of the tokens.** The cost of a search is running the program.
- **Pipeline searches send fewer calls than runs times three.** A stage whose instruction and input have not changed is read from the completion cache. Calls answered from the cache are not counted above.
- **No outside model was used,** so the searches cost GPU time only.

## Cost to run

One claim at a time, 50 validation claims:

| Variant | Calls | Prompt tokens | Completion tokens | Seconds, median | Seconds, 95th percentile |
| --- | --- | --- | --- | --- | --- |
| Base, one call (zero-shot) | 1 | 2,998 | 254 | 2.8 | 4.1 |
| Base, few-shot | 1 | 8,804 | 213 | 2.5 | 4.2 |
| Base, pipeline with GEPA (C) | 3 | 5,100 | 528 | 6.0 | 7.3 |
| SFT adapter, one call | 1 | 2,998 | 161 | 2.2 | 5.5 |
| DPO adapter, one call (also the hybrid) | 1 | 2,998 | 331 | 3.8 | 8.2 |
| DPO adapter, pipeline with GEPA | 3 | 4,941 | 818 | 10.2 | 15.8 |

64 claims at a time, 320 validation claims:

| Variant | Claims per minute | GPU seconds per claim |
| --- | --- | --- |
| Base, one call (zero-shot) | 163 | 0.37 |
| Base, few-shot | 108 | 0.56 |
| Base, pipeline with GEPA (C) | 118 | 0.51 |
| SFT adapter, one call | 145 | 0.41 |
| DPO adapter, one call (also the hybrid) | 119 | 0.51 |
| DPO adapter, pipeline with GEPA | 81 | 0.74 |

- **SFT is the fastest variant one claim at a time** (2.2 s). It writes the shortest outputs.
- **DPO is slower than SFT on the same prompt** because its outputs are longer (331 tokens against 161).
- **Few-shot is quick one at a time and slow in batch.** The server caches the demonstrations, so one claim waits 2.5 s, but a batch does 108 claims a minute against 163 for zero-shot.
- **The pipeline's three calls cost less than three times one call.** The formal check reads only the claim, not the prior art.
- **Few-shot is the most expensive prompt:** 8,927 prompt tokens a claim, 2.9 times zero-shot, for +0.013.

## Limits

- **SFT and few-shot were timed in a later session** on the same machine, with both adapters loaded in the server. The other rows are from the first session.
- **One GPU, one session, 50 and 320 claims.** Repeating the same variant moved the median by about 10%.
- **GPU hours, not dollars.** Multiply by the hourly price of the machine.
- **Failed runs are not counted:** the first pipeline and its search, and one void search session on the adapter.
