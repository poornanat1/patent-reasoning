# Prompt optimization: the pipeline, the feedback and the GEPA setup

> **Update.** The session has run. Results are in [gepa.md](gepa.md). The first pipeline failed and its stages were changed: the table below describes the fixed version, and gepa.md says what changed and why.

**What this covers.** How experiment C is built: the examination task as three DSPy modules, the per-example score and written feedback GEPA optimizes against, and the single GPU session that runs the optimization. Nothing has been optimized yet. This report fixes the setup, and how the result will be read, before any result exists.

**Result.**

- **The task is split into three model calls:** `ClaimParser` reads the claim, `EvidenceMapper` maps each limitation to passages, `RejectionAnalyzer` decides the grounds. Their outputs are assembled into the same JSON every other variant writes, so the same scoring applies.
- **Everything except the instructions is held fixed:** the same input, the same rendering of claim and art, greedy decoding with thinking off, and the same grammar, split by stage.
- **GEPA rewrites only the three system messages,** one stage at a time, from written feedback.
- **The model that rewrites them is Qwen3-8B itself.** No stronger model takes part, so the comparison stays between two ways of improving the same model.
- **The feedback comes from the existing checks.** Each example gets a score from its decision, its citations and its agreement with the examiner's pin cites, and text that names the examiner's decision, the examiner's reasoning and each bad citation by ID.
- **GEPA reads train examples only.** Validation stays untouched, so the optimized prompt is compared on validation on the same terms as SFT and DPO.
- **The loop runs end to end** with a scripted model, and both programs produce valid outputs on four train examples with the local 4-bit model. No score here means anything yet.
- **The serving path is checked.** On 64 validation claims the server received the same prompts as the in-process zero-shot run and gave the same decision on 62. A 260-run trial of the search took under 5 minutes. The full session below has not finished.

Pipelines:

- `src/patent_reasoning/optim/`: `modules.py` (the programs), `feedback.py` (score and feedback), `client.py` (the task model)
- `scripts/optimize_gepa.py configs/optim/gepa_base_modular.yaml` (instructions in `configs/prompts/`)
- `scripts/run_program.py configs/generation/gpu_base_gepa.yaml` (generations, scored by `scripts/score.py`)
- `scripts/run_gepa.sh` on the GPU: the server, the seed programs, both optimizations and their validation generations

## The pipeline

| Stage | Reads | Writes |
| --- | --- | --- |
| `ClaimParser` | The claim, its limitations, its parent claims | A formal check: an analysis and a yes or no verdict for indefiniteness (112) and for eligibility (101) |
| `EvidenceMapper` | The claim and every cited document and passage, exactly as the one-call prompt shows them | `claim_mapping`: per limitation, whether it is disclosed, the document and the passages |
| `RejectionAnalyzer` | The claim, the formal check, the list of documents, the mapping with the text of the passages it cites | `explanation`, `grounds`, `evidence_status` |

- **The analyzer does not reread the art.** It sees only the passages the mapper cited. A limitation the mapper missed stays missed, which makes the mapper's instruction worth optimizing.
- **The grammar is the one-call grammar, cut in two.** The mapper writes one entry per limitation, in order, quoting it exactly. The analyzer has the same three decision shapes as before, with the reference counts per statute. The parser writes two strings with length caps.
- **Assembly follows the fixed prompt's convention:** a rejection on 101 or 112 alone carries no mapping.
- **Document and passage IDs are still not constrained,** so a citation outside the input stays possible and is still measured.
- **A stage cut off at its token limit** makes the whole output unreadable, counted as it is for every other variant.

`SingleCall` is the same task as a one-module program. With its seed instruction it sends exactly the zero-shot prompt and schema of experiment A, which a test checks message for message. It serves two purposes: a check of the serving path, and an ablation of the pipeline.

**How DSPy is used.** Each stage holds a `dspy.Predict` whose signature instructions are its system message. That is the text GEPA reads and replaces. The call itself does not go through a DSPy adapter: an adapter cannot carry a different grammar for every example, and the grammar is what makes the outputs comparable across variants. The stage builds its own two messages, calls the model with its schema, and records the same trace a `Predict` records.

**The task model** is a vLLM server on the GPU, because GEPA calls the model from many threads and the server batches them. The weights, the chat template with thinking off, the llguidance backend and the compact JSON are the same as in the in-process generator. Decoding is greedy, so each distinct request is sent once and then read from a cache on disk.

## The score and the feedback

The reported metrics are rates over a split. GEPA needs a number per example. Each example has up to three parts, each between 0 and 1:

| Part | Weight | What it is | Applies when |
| --- | --- | --- | --- |
| Decision | 0.70 | Overlap of predicted and gold decision classes (Jaccard): 1 for an exact match, partial credit for one right ground of several | Always |
| Citations | 0.15 | Mean of four shares: cited passages that exist, belong to their document and lexically support their limitation; references that are in the input; disclosed limitations with a valid passage; "supported" claimed with every limitation mapped | The output cites something |
| Agreement | 0.15 | Share of the examiner's pinned limitations marked disclosed with at least one of the same passages | The examiner pinned any |

- **The score is the weighted mean of the parts that apply.** An exact decision scores at least 0.7 and a wholly wrong one at most 0.3.
- **Class balance comes from the sample, not the score.** A mean over examples follows macro-F1 only when the classes are even, so GEPA's examples are drawn with equal numbers per class.
- **The parts reuse `eval.decision` and `eval.faithfulness`,** the functions behind every reported number.

The feedback is text, written per example:

- **The decision:** the examiner's grounds and references next to the model's, then the kind of error. A false rejection, a false allowance, a 102 called 103 or the reverse, a missed or invented 112 or 101, and different references are each named in a sentence.
- **The examiner's reasoning,** up to 1,500 characters, when the target has any.
- **Citation problems by ID:** a reference or passage not in the input, a passage under the wrong document, a passage that shares almost no words with its limitation, a limitation marked disclosed without a valid passage, "supported" overclaimed.
- **Disagreement with the examiner's pin cites,** per limitation: the passages the examiner cited and what the model cited instead.

Each stage is told about the part it controls. The parser gets the decision feedback. The mapper gets the two decisions, the citation problems and the pin cites. The analyzer gets the decision feedback and the evidence status. The score is the same for all three.

## The optimization

| Setting | Value | Why |
| --- | --- | --- |
| Examples to reflect on | 200 from train, 40 per class | GEPA draws minibatches of 3 from these |
| Examples to select on | 150 from train, 30 per class | Every accepted candidate is scored on all of them |
| Sampling | One claim per application, no application in both sets | Claims of one application share art and an examiner |
| Budget | 3,000 program runs on one example | Bounds the search: 20 full passes over the selection set |
| Reflection model | Qwen3-8B, the same server, temperature 0.7, thinking off | The optimization uses no model but the one it optimizes |
| Passages shown to the reflection model | First 240 characters of each | Three examples must fit its 32k context |
| Threads | 32 | The server batches them |
| Seed | 42 | |

- **The reflection model sees train examples only:** inputs with shortened passages, the model's outputs, and the feedback above. It never sees validation, test or OOD data.
- **Why not a stronger reflection model.** GEPA is usually run with one, and it would likely write better instructions. It would also bring in knowledge the 8B model does not have, and the result would no longer show what this model can do with a better prompt. Fine-tuning gets no outside model either.
- **Thinking is off for reflection.** DSPy asks the reflection model for JSON under a grammar, which leaves no room for a thinking block.
- **The result is the candidate with the best mean score on the selection set.** Its instructions are written to `configs/prompts/` and committed.
- **Tracked for the efficiency comparison:** program runs, task-model calls and tokens, reflection calls and tokens, and wall time, in `result.json` and MLflow.

**How it will be read.** Fixed before running:

- **Experiment C is the pipeline with GEPA's instructions.** It is scored once on validation and goes to test and OOD whatever the validation score is.
- **Main comparison:** greedy validation macro-F1 against zero-shot (0.237) and few-shot (0.250), with the paired bootstrap. Next to it: false rejection and false allowance rates, citation precision, and the pin-cite agreement.
- **Against fine-tuning:** the same comparison with SFT (0.456 greedy), reported whichever way it goes.
- **Two controls separate the effects.** The pipeline with its seed instructions shows what the three stages do without GEPA. GEPA over the one-call prompt, at the same budget, shows what GEPA does without the pipeline.
- **The serving check:** the zero-shot prompt through the server should reproduce the in-process zero-shot score. Batched greedy decoding can differ on near-ties, so a small difference is expected and will be reported.

## The GPU session

`scripts/run_gepa.sh`, on one A100:

1. Start the vLLM server for Qwen3-8B in bf16.
2. Validation with the zero-shot prompt through the server, and with the seed pipeline.
3. GEPA over the pipeline, then validation with its instructions.
4. GEPA over the one-call prompt, then validation with its instruction.

Every step resumes. From the trial, the full session should take about three hours.

## Limits

- **The score is a stand-in for macro-F1.** It is a per-example mean on a balanced sample. A prompt can gain on it without gaining on validation macro-F1, where the classes are not even.
- **Citation checks are lexical.** The feedback can call a passage unsupported when it paraphrases the limitation, as in every report that uses citation precision.
- **The examiner's reasoning is about the claim, not always this claim alone.** Some targets restate a parent claim's rejection. The feedback passes that on as written.
- **The selection set is 150 examples.** Two candidates a few points apart on it are not distinguishable, and the winner's score on it is optimistic.
- **The pipeline spends more model calls per claim** than every other variant: three against one. The comparison holds the input fixed, not the compute. The efficiency comparison reports the difference.
- **One search, one seed.** GEPA is stochastic through the reflection model, so a second run would give different instructions.
- **The reflection model is small.** An 8B model without thinking may write weak or bloated instructions, and it reads shortened passages. A null result here says less about GEPA than about GEPA with this reflector.
