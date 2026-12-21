#!/usr/bin/env bash
# On the GPU machine: the evidence and optimization ablations, on validation only.
#
# Starts a vLLM server for Qwen3-8B with the SFT and DPO adapters registered as "sft" and "dpo".
#
#   1. the SFT adapter with its trained prompt through the server (check: should match gpu_sft)
#   2. evidence: zero-shot, SFT and DPO on each ablated validation set
#      (scripts/build_evidence_ablation.py; copy data/interim/evidence_ablation/ over first)
#   3. latency of the SFT adapter and of few-shot, which earlier sessions did not time
#   4. optimization: the GEPA search on the base pipeline again with another seed, and the
#      runner-up of the first search, both scored on validation
#
# Needs: what scripts/run_gepa.sh needs, and checkpoints/sft/final and checkpoints/dpo/final
# copied over. Every step resumes.
#
# Usage: nohup scripts/run_ablations.sh > run_ablations.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

step() { echo "== $* $(date '+%F %T')"; }

test -f checkpoints/sft/final/adapter_model.safetensors
test -f checkpoints/dpo/final/adapter_model.safetensors
if ! curl -sf localhost:8000/v1/models | grep -q '"id":"sft"'; then
  step "start server"
  pkill -f 'vllm serve' && sleep 20 || true
  nohup vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --port 8000 --seed 42 --max-model-len 32768 --gpu-memory-utilization 0.9 \
    --enable-prefix-caching --enable-lora --max-lora-rank 16 \
    --lora-modules sft=checkpoints/sft/final dpo=checkpoints/dpo/final \
    --structured-outputs-config '{"backend": "guidance", "disable_any_whitespace": true}' \
    > vllm_server_ablations.log 2>&1 &
  until curl -sf localhost:8000/health >/dev/null; do
    kill -0 $! 2>/dev/null || { echo "server exited; see vllm_server_ablations.log"; exit 1; }
    sleep 10
  done
fi

step "gpu_sft_single_server val"
python scripts/run_program.py configs/generation/gpu_sft_single_server.yaml --split val
for condition in retrieved half no_passages swapped_text; do
  for variant in gpu_sft_single_server gpu_dpo_single_server gpu_base_single_server; do
    step "$variant $condition"
    python scripts/run_program.py "configs/generation/$variant.yaml" --split val \
      --evidence "$condition"
  done
done

step "latency"
python scripts/measure_latency.py configs/generation/gpu_sft_single_server.yaml \
  configs/generation/gpu_base_few_shot_server.yaml --out docs/results/latency.json

if [ ! -f configs/prompts/gepa_base_modular_seed43.json ]; then
  step "optimize gepa_base_modular, seed 43"
  python scripts/optimize_gepa.py configs/optim/gepa_base_modular.yaml --seed 43
fi
step "gpu_base_gepa seed 43 val"
python scripts/run_program.py configs/generation/gpu_base_gepa.yaml --split val \
  --instructions configs/prompts/gepa_base_modular_seed43.json --as seed43
step "gpu_base_gepa runner-up val"
python scripts/run_program.py configs/generation/gpu_base_gepa.yaml --split val \
  --instructions configs/prompts/gepa_base_modular_runner_up.json --as runner_up
step done
