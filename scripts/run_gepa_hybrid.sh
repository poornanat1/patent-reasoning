#!/usr/bin/env bash
# On the GPU machine: the GEPA search of scripts/run_gepa.sh, on the DPO adapter (the hybrid).
#
# Starts a vLLM server for Qwen3-8B with the adapter registered as "dpo". The base model stays
# served under its own name: it is GEPA's reflection model, as in the search on the base model.
#
#   1. the adapter with its trained prompt through the server (check: should match gpu_dpo)
#   2. the three-stage pipeline on the adapter, seed instructions
#   3. GEPA over the pipeline and over the one-call prompt, then both results on validation
#   4. both results on test and OOD, so this session is the only one needed. Which of the two
#      is the hybrid is decided on validation, and only that one is scored on test and OOD.
#
# GEPA reads train examples only.
#
# Needs: what scripts/run_gepa.sh needs, and checkpoints/dpo/final copied over. Every step
# resumes. Afterwards, copy back data/interim/generations/, data/interim/optim/,
# configs/prompts/ and mlflow.db.
#
# Usage: nohup scripts/run_gepa_hybrid.sh > run_gepa_hybrid.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

step() { echo "== $* $(date '+%F %T')"; }

test -f checkpoints/dpo/final/adapter_model.safetensors
if ! curl -sf localhost:8000/v1/models | grep -q '"id":"dpo"'; then
  step "start server"
  pkill -f 'vllm serve' && sleep 20 || true
  nohup vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --port 8000 --seed 42 --max-model-len 32768 --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --enable-lora --max-lora-rank 16 --lora-modules dpo=checkpoints/dpo/final \
    --structured-outputs-config '{"backend": "guidance", "disable_any_whitespace": true}' \
    > vllm_server_hybrid.log 2>&1 &
  until curl -sf localhost:8000/health >/dev/null; do
    kill -0 $! 2>/dev/null || { echo "server exited; see vllm_server_hybrid.log"; exit 1; }
    sleep 10
  done
fi

for variant in gpu_dpo_single_server gpu_dpo_modular; do
  step "$variant val"
  python scripts/run_program.py "configs/generation/$variant.yaml" --split val
done
for program in modular single; do
  if [ ! -f "configs/prompts/gepa_dpo_$program.json" ]; then
    step "optimize gepa_dpo_$program"
    python scripts/optimize_gepa.py "configs/optim/gepa_dpo_$program.yaml"
  fi
done
for split in val test ood_test; do
  for variant in gpu_dpo_gepa gpu_dpo_gepa_single; do
    step "$variant $split"
    python scripts/run_program.py "configs/generation/$variant.yaml" --split "$split"
  done
done
step done
