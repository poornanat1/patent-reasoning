# DPO: the training setup

> **Update.** The session has run. Results are in [dpo.md](dpo.md).

**What this covers.** How experiment E, DPO from the SFT adapter, is configured: what the policy and the reference are, the settings and why, the checks the trainer runs before the first step, and the single GPU session that produces the model. No DPO model has been trained yet. This report fixes the setup before any result exists.

**Result.**

- **The policy starts as the SFT adapter, and the reference is a frozen copy of it.** Both sit on the same 4-bit base SFT trained on. The loss starts at exactly ln 2 (0.6931), which is what DPO gives when the two are equal.
- **The trainer runs end to end.** A CPU run with a tiny random model, a tiny adapter and real pairs, on the pinned library versions, trains, evaluates, checkpoints and saves.
- **That run caught a resume bug that would have been silent.** When a checkpoint holds two adapters, the library reloads only the reference on resume. The policy restarts from the SFT weights while the optimizer carries on. The script now reloads the policy itself and checks it.
- **The settings are fixed:** β 0.1, learning rate 2e-5, 2 epochs, 16 pairs per step, on about 4,100 pairs.
- **Not yet run on the GPU.** Speed and memory under 4-bit loading on the A100 are estimates until the session below runs. Train also still lacks its model-error pairs, which that session builds first.

Pipelines:

- `scripts/train_dpo.py configs/training/dpo.yaml` (adapter in `checkpoints/dpo/final`)
- `scripts/run_dpo.sh` on the GPU: train samples, pair rebuild, training and every generation
- `configs/generation/gpu_dpo.yaml` and `gpu_dpo_mid.yaml` for evaluation

## Policy and reference

DPO compares two models on each pair: the policy being trained, and a reference that stays fixed. The loss rewards the policy for raising the chosen output's likelihood, relative to the reference, by more than it raises the rejected output's.

- **The base** is Qwen3-8B in 4-bit NF4, loaded exactly as for SFT.
- **The policy** is the SFT adapter (`checkpoints/sft/final`), loaded as trainable.
- **The reference** is a second copy of that adapter on the same base, frozen. TRL's DPO trainer creates it when it is handed a model that already carries an adapter.

So no new adapter is stacked on the SFT one, and nothing is merged into the base. DPO moves the SFT adapter's own weights, and the result is one adapter of the same shape, evaluated the same way as SFT: on the bf16 weights with vLLM.

The pairs reach the trainer as prompt, chosen and rejected text ([preferences.md](preferences.md)). The prompt is the zero-shot prompt under the chat template with thinking off, as in SFT and generation. Both completions are serialized as the model writes them and end with the end token.

## Settings

| Setting | Value | Why |
| --- | --- | --- |
| Loss | sigmoid (standard DPO) | The baseline form; variants are for an ablation |
| β | 0.1 | TRL's default. Sets how strongly moving away from the SFT model is penalized |
| Learning rate | 2e-5, cosine, 10% warmup | A tenth of SFT's. DPO adjusts the adapter and should not retrain it |
| Epochs | 2 | About 514 steps on 4,100 pairs |
| Batch | 2 pairs per step, accumulated over 8 | 16 pairs per update. A pair is two sequences, so memory matches SFT's 4 sequences |
| Sequence limit | 4,096 tokens | The SFT limit. Pairs over it were already dropped at build time |
| Reference log-probabilities | computed once, before training | The reference never changes, so one pass replaces one per step |
| Dropout | off | TRL's default for DPO, in both policy and reference |
| Eval loss | 200 validation pairs, every 32 steps | |
| Checkpoints | every 32 steps, all kept | The checkpoint to evaluate is chosen on validation |

**Length.** The loss sums log-probabilities over each whole completion. The two sides of a pair can differ a lot in length: a templated false allowance is one line, against several paragraphs of examiner reasoning. TRL has an option that down-weights the longer side's extra tokens (`ld_alpha`). It is off here, so the first run is plain DPO. The pair budget already keeps the templated decision pairs to 15% of the set. If the model's explanations get longer or shorter after DPO, this option is the first thing to try.

**Which checkpoint.** DPO can overfit within an epoch, and its loss doesn't measure the task. The run generates on validation with two adapters: the final one, and the checkpoint nearest half the steps. The choice between them uses validation macro-F1 and the citation metrics, by the same rule as for SFT: keep the final adapter unless the other is outside its 95% interval. Only the chosen adapter is scored on test and OOD.

## Checks before training

The script stops unless all of these hold, and prints what it found:

- **Only the policy trains.** Every trainable tensor belongs to the policy adapter, and each equals its frozen counterpart in the reference.
- **Nothing is truncated.** No prompt plus completion exceeds 4,096 tokens, and no pair was dropped by the trainer.
- **The loss covers the right text.** The first pair's completions start with the opening brace of the output and end with the end token. The prompt ends with the empty thinking block.
- **The pairs include the model's own errors.** Training refuses to start on train pairs with none of the `model_*` types.

## The smoke test

No GPU was available, so the trainer was run on CPU with the pinned versions (TRL 1.18, peft 0.21.3, transformers 5.22.2, torch 2.14):

- a random two-layer model with Qwen3's tokenizer and chat template
- a rank-4 adapter with non-zero weights standing in for the SFT adapter
- 12 real train pairs and 4 real validation pairs, without quantization

What it showed:

- **The first loss is 0.6931.** That is ln 2, the DPO loss when the policy and the reference agree on every pair.
- **Rewards move after the first update,** and the eval loss, reward accuracy and margins are logged.
- **The saved adapter holds the policy only,** differs from the starting adapter in all 28 tensors, and loads on a fresh base.
- **Resume was broken.** A checkpoint stores the policy adapter at its top level and the reference in a subfolder. On resume, transformers reloads only the adapters in subfolders. The policy went back to the SFT weights: the reward on the chosen outputs was −0.0030 at the checkpoint and −0.0001 after resuming. With the fix, the script loads the policy from the checkpoint, checks that it differs from the reference, and checks again after training. The resumed reward is then −0.0031.

**What the smoke test doesn't cover:** 4-bit loading, GPU memory at 4,096 tokens, and speed. The GPU session runs a 4-step smoke test of its own before the full run.

## The GPU session

`scripts/run_dpo.sh` does everything in one session on one A100 80 GB, and every step resumes:

1. Sample the SFT adapter on train: 4 samples per example at T=1, with their text.
2. Rebuild the preference pairs, now with the train model-error pairs.
3. Run the 4-step smoke test, then train DPO.
4. Generate on validation with the final and the halfway adapter: greedy, plus 16 sampled decisions for the thresholds.
5. Generate on test and OOD with both, so no second session is needed.

Rough time, from the SFT runs: about 3 hours of sampling, about 1 hour for the reference pass, about 8 hours of training (a DPO step handles 32 sequences against SFT's 16, at 28 seconds per SFT step), and about 7 hours of generation. That is about 19 hours, close to the SFT ablation session.

## Open before training

- **The train model-error pairs are unaudited.** The audit covered validation pairs from greedy outputs ([preference_audit.md](preference_audit.md)). Sampled train outputs should get a short review once step 2 has built them. The session doesn't pause for it, so the review happens on the copied-back pairs, before any DPO result is read.
- **Memorized train examples.** The SFT model was trained on these examples, so it may make few errors on them, and the model-error quotas may not fill. The pair summary will show the counts.
