#!/usr/bin/env bash
# On the GPU machine: prompt optimization of the frozen base model with GEPA, on one A100.
#
# Starts a vLLM server for Qwen3-8B (bf16, the same weights and grammar backend the
# fixed-prompt variants use in process), then, on validation:
#
#   1. the zero-shot prompt through the server      (check: should match gpu_base_zero_shot)
#   2. the three-stage pipeline, seed instructions  (where GEPA starts)
#   3. GEPA over the pipeline, then its result      (Experiment C)
#   4. GEPA over the one-call prompt, then its result (the ablation without the pipeline)
#
#   5. Experiment C on test and OOD, with the instructions already fixed
#
# GEPA reads train examples only.
#
# GEPA's reflection model is the same server: Qwen3-8B rewrites its own instructions.
#
# Needs: the pinned environment plus `uv pip install "dspy==3.4.1"`, and data/processed/splits/
# copied over. Every step resumes, so rerun after a stop. Afterwards, copy back
# data/interim/generations/, data/interim/optim/, configs/prompts/ and mlflow.db.
#
# Usage: nohup scripts/run_gepa.sh > run_gepa.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

step() { echo "== $* $(date '+%F %T')"; }

if ! curl -sf localhost:8000/health >/dev/null; then
  step "start server"
  nohup vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --port 8000 --seed 42 --max-model-len 32768 --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --structured-outputs-config '{"backend": "guidance", "disable_any_whitespace": true}' \
    > vllm_server.log 2>&1 &
  until curl -sf localhost:8000/health >/dev/null; do
    kill -0 $! 2>/dev/null || { echo "server exited; see vllm_server.log"; exit 1; }
    sleep 10
  done
fi

for variant in gpu_base_single_server gpu_base_modular; do
  step "$variant val"
  python scripts/run_program.py "configs/generation/$variant.yaml" --split val
done
for program in modular single; do
  if [ ! -f "configs/prompts/gepa_base_$program.json" ]; then
    step "optimize gepa_base_$program"
    python scripts/optimize_gepa.py "configs/optim/gepa_base_$program.yaml"
  fi
done
step "gpu_base_gepa val"
python scripts/run_program.py configs/generation/gpu_base_gepa.yaml --split val
step "gpu_base_gepa_single val"
python scripts/run_program.py configs/generation/gpu_base_gepa_single.yaml --split val
for split in test ood_test; do
  step "gpu_base_gepa $split"
  python scripts/run_program.py configs/generation/gpu_base_gepa.yaml --split "$split"
done
step done
