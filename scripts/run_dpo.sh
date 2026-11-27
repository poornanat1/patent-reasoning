#!/usr/bin/env bash
# On the GPU machine: everything DPO needs in one session, on one A100 80 GB.
#
#   1. Sample the SFT adapter on train (4 samples per example, with text), for the pairs
#      built from its own errors (~3 h).
#   2. Rebuild the preference pairs with those samples.
#   3. Train DPO from the SFT adapter (configs/training/dpo.yaml), after a 4-step smoke run.
#   4. Generate on validation with the final adapter and with the checkpoint nearest half
#      the steps (copied to checkpoints/dpo/mid): greedy, plus 16 sampled decisions each.
#   5. Generate on test and OOD with both, so the session is the only one needed. The
#      adapter is chosen on validation alone, and only the chosen one is scored on test
#      and OOD.
#
# Needs: the pinned environment (docs/reproducing.md), and copied over:
# data/processed/splits/, data/interim/claim_records/claims.jsonl (for the pair build),
# data/interim/generations/gpu_sft/val.jsonl (the validation model-error pairs) and
# checkpoints/sft/final/. Every step resumes, so rerun after a stop. Afterwards, copy back
# data/interim/generations/, data/processed/preferences/, docs/results/preferences_summary.json,
# checkpoints/dpo/ and mlflow.db (as mlflow_pod.db).
#
# Usage: nohup scripts/run_dpo.sh > run_dpo.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

step() { echo "== $* $(date '+%F %T')"; }

step "train samples"
python scripts/sample_decisions.py configs/generation/gpu_sft.yaml --split train --n 4 --texts

step "build pairs"
test -f data/interim/generations/gpu_sft/val.jsonl  # or validation gets no model-error pairs
python scripts/build_preferences.py

if [ ! -f checkpoints/dpo/final/adapter_config.json ]; then
  if ! ls -d checkpoints/dpo/checkpoint-* >/dev/null 2>&1; then
    step "dpo smoke"
    python scripts/train_dpo.py configs/training/dpo.yaml --max-steps 4 --out-dir checkpoints/dpo-smoke
    rm -rf checkpoints/dpo-smoke
  fi
  step "train dpo"
  resume=()
  ls -d checkpoints/dpo/checkpoint-* >/dev/null 2>&1 && resume=(--resume)
  python scripts/train_dpo.py configs/training/dpo.yaml "${resume[@]}"
fi

if [ ! -f checkpoints/dpo/mid/adapter_config.json ]; then
  last=$(ls -d checkpoints/dpo/checkpoint-* | sed 's/.*checkpoint-//' | sort -n | tail -1)
  mid=$(ls -d checkpoints/dpo/checkpoint-* | sed 's/.*checkpoint-//' | sort -n |
        awk -v half=$((last / 2)) '{d = $1 > half ? $1 - half : half - $1} NR == 1 || d < best {best = d; pick = $1} END {print pick}')
  step "mid checkpoint is checkpoint-$mid of $last"
  mkdir -p checkpoints/dpo/mid
  cp checkpoints/dpo/checkpoint-"$mid"/adapter_config.json \
     checkpoints/dpo/checkpoint-"$mid"/adapter_model.safetensors checkpoints/dpo/mid/
  echo "$mid" > checkpoints/dpo/mid/step.txt
fi

for split in val test ood_test; do
  for variant in gpu_dpo gpu_dpo_mid; do
    step "$variant $split greedy"
    python scripts/generate.py "configs/generation/$variant.yaml" --split "$split"
    step "$variant $split samples"
    python scripts/sample_decisions.py "configs/generation/$variant.yaml" --split "$split" --n 16
  done
done
step done
