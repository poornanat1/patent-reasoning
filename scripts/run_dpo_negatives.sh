#!/usr/bin/env bash
# On the GPU machine: the SFT adapter's own outputs on train, for the model-error DPO pairs.
#
# 4 samples per train example at T=1 from checkpoints/sft/final, with their full text, into
# data/interim/generations/gpu_sft/train.samples.jsonl (~3 h on one A100 80 GB). Resumes
# after a stop. Afterwards, copy that file back and rerun scripts/build_preferences.py.
#
# Needs: the pinned environment (docs/reproducing.md), data/processed/splits/train.jsonl
# and checkpoints/sft/final/ copied over.
#
# Usage: nohup scripts/run_dpo_negatives.sh > run_dpo_negatives.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
echo "== train samples $(date '+%F %T')"
python scripts/sample_decisions.py configs/generation/gpu_sft.yaml --split train --n 4 --texts
echo "== done $(date '+%F %T')"
