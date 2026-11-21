#!/usr/bin/env bash
# On the GPU machine: the oversampling ablation and every generation the SFT comparison needs,
# under the raised token limit (max_new_tokens 3072).
#
#   1. Both baselines on val, test and OOD, regenerated under the new limit.
#   2. The SFT adapter (checkpoints/sft/final) on val, test and OOD: greedy, plus 16 sampled
#      decisions per example for the thresholds.
#   3. Train the oversampled adapter (configs/training/sft_upweight.yaml, ~14.5 h).
#   4. The same generations as step 2 for the oversampled adapter.
#
# Test and OOD are generated for both adapters so the run needs one session. The adapter is
# chosen on validation alone, and only the chosen one is scored on test and OOD.
#
# Needs: the pinned environment (docs/reproducing.md), data/processed/splits/ and
# checkpoints/sft/final/ copied over, and no earlier outputs in data/interim/generations/
# (generation resumes from whatever it finds there). Every step resumes, so rerun after a
# stop. Afterwards, copy back data/interim/generations/, checkpoints/sft_upweight/ and
# mlflow.db (as mlflow_pod.db).
#
# Usage: nohup scripts/run_sft_ablation.sh > run_sft_ablation.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
SPLITS=(val test ood_test)

step() { echo "== $* $(date '+%F %T')"; }

for split in "${SPLITS[@]}"; do
  for variant in gpu_base_zero_shot gpu_base_few_shot; do
    step "$variant $split"
    python scripts/generate.py "configs/generation/$variant.yaml" --split "$split"
  done
done

adapter_runs() {
  local variant=$1
  for split in "${SPLITS[@]}"; do
    step "$variant $split greedy"
    python scripts/generate.py "configs/generation/$variant.yaml" --split "$split"
    step "$variant $split samples"
    python scripts/sample_decisions.py "configs/generation/$variant.yaml" --split "$split" --n 16
  done
}

adapter_runs gpu_sft

if [ ! -f checkpoints/sft_upweight/final/adapter_config.json ]; then
  step "train sft_upweight"
  resume=()
  ls -d checkpoints/sft_upweight/checkpoint-* >/dev/null 2>&1 && resume=(--resume)
  python scripts/train_sft.py configs/training/sft_upweight.yaml "${resume[@]}"
fi

adapter_runs gpu_sft_upweight
step done
