#!/usr/bin/env bash
# On the GPU machine: the DPO pair ablation, on one A100 80 GB (about 15 hours).
#
# Trains DPO twice from the SFT adapter, each time on a subset of the pair types the DPO run
# used, and generates on validation with each final adapter: greedy, plus 16 sampled
# decisions for the thresholds. Nothing else changes against configs/training/dpo.yaml.
# Validation only: test and OOD are not generated.
#
#   no_templates: without false_rejection and false_allowance (3,452 pairs)
#   model_only:   only the pairs from the SFT model's own errors (1,652 pairs)
#
# Needs: the pinned environment (docs/reproducing.md), and copied over:
# data/processed/splits/, data/processed/preferences/ and checkpoints/sft/final/. Every step
# resumes, so rerun after a stop. Afterwards, copy back data/interim/generations/,
# checkpoints/dpo_no_templates/, checkpoints/dpo_model_only/ and mlflow.db.
#
# Usage: nohup scripts/run_dpo_ablation.sh > run_dpo_ablation.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

step() { echo "== $* $(date '+%F %T')"; }

# The shorter run first, so a result exists early.
for variant in model_only no_templates; do
  out=checkpoints/dpo_$variant
  if [ ! -f "$out/final/adapter_config.json" ]; then
    step "train $variant"
    resume=()
    ls -d "$out"/checkpoint-* >/dev/null 2>&1 && resume=(--resume)
    python scripts/train_dpo.py "configs/training/dpo_$variant.yaml" "${resume[@]}"
  fi
  step "gpu_dpo_$variant val greedy"
  python scripts/generate.py "configs/generation/gpu_dpo_$variant.yaml" --split val
  step "gpu_dpo_$variant val samples"
  python scripts/sample_decisions.py "configs/generation/gpu_dpo_$variant.yaml" --split val --n 16
done
step done
