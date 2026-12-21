# Docs

- [SPEC.md](SPEC.md): the full design. It covers the task, labels, evidence, splits, the experiment matrix, metrics and training defaults.
- [reproducing.md](reproducing.md): every command, from downloading the data to training.
- [schemas/](schemas/): the data contracts (`Example`, `ModelOutput`), as JSON Schema with two worked examples.

## Reports

Each report opens with what it covers and its result. They are listed in the order the work was done.

**Data**

1. [oard_audit_findings.md](reports/oard_audit_findings.md): what the USPTO Office Action Research Dataset contains, and how far its labels can be trusted
2. [feasibility.md](reports/feasibility.md): whether labels, office action text, claims and prior art can be joined into traceable examples
3. [claim_level_dataset.md](reports/claim_level_dataset.md): one record per claim, and the evidence passages each input shows
4. [sft_corpus.md](reports/sft_corpus.md): which records become training examples, and why the rest are excluded
5. [splits_and_preferences.md](reports/splits_and_preferences.md): family-disjoint splits and DPO preference pairs
6. [dataset_v1.md](reports/dataset_v1.md): two manual audits, the fixes they led to, and the frozen dataset v1

**Models**

7. [base_model.md](reports/base_model.md): the base model, the prompt, and constrained generation
8. [evaluation.md](reports/evaluation.md): the scoring rubric, fixed before any training
9. [baselines.md](reports/baselines.md): zero-shot and few-shot Qwen3-8B, with a review of 50 failures
10. [sft.md](reports/sft.md): the QLoRA SFT adapter on validation, decision thresholds, and a review of 50 failures
11. [held_out.md](reports/held_out.md): the oversampling ablation, the choice of adapter, and the held-out test and OOD scores
12. [preferences.md](reports/preferences.md): the refined DPO preference pairs, including pairs from the SFT model's own errors
13. [preference_audit.md](reports/preference_audit.md): a manual audit of 87 preference pairs, and the rule changes that remove the ambiguous ones
14. [dpo_setup.md](reports/dpo_setup.md): how DPO is configured to start from the SFT adapter, the checks before training, and the GPU session plan
15. [dpo.md](reports/dpo.md): DPO against SFT on validation and test, the checkpoint choice, and why it did not help
16. [dpo_ablation.md](reports/dpo_ablation.md): the decisions DPO broke, a 102/103 bias in the pairs, and the pair ablation that tested it
17. [gepa_setup.md](reports/gepa_setup.md): the three-module DSPy pipeline, the per-example score and feedback for GEPA, and the optimization plan
18. [gepa.md](reports/gepa.md): GEPA on the frozen base model: the optimized pipeline beats zero-shot and few-shot, and stays far below SFT
19. [comparison.md](reports/comparison.md): the optimized pipeline against SFT and DPO on validation, test and OOD: fine-tuning wins on every split
20. [hybrid.md](reports/hybrid.md): GEPA on the DPO adapter: no prompt beats the trained one, and the pipeline hurts the adapter
21. [efficiency.md](reports/efficiency.md): what each variant costs to build and to run: GPU hours, calls, tokens and latency
22. [benchmark.md](reports/benchmark.md): the final benchmark: all six variants on test and OOD, with decisions, citations and cost
23. [statistics.md](reports/statistics.md): intervals, corrected p-values and paired errors for every pair of variants
24. [ablations.md](reports/ablations.md): evidence ablations (the models read the passages) and optimization ablations (the GEPA gain did not repeat)

The first three reports were written on early samples, and sft.md on an earlier token limit. The banners at the top of each one point to the current numbers.

## Raw outputs

- [results/](results/): machine-written summaries the pipeline regenerates, including the dataset v1 manifest
- [audits/](audits/): the hand-labeled audit samples and verdicts (dataset and preference pairs), and the failure reviews of each variant. The split builder reads the verdicts to drop audited errors from evaluation, so treat them as inputs, not just records.
