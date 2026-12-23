#!/bin/bash
# Start both models, one per T4. Safe to rerun: skips a port that already answers.
# --enforce-eager: without it both engines sat >6 min at 0% GPU before serving (vLLM 0.35, Qwen3.5 hybrid).
# T4 has no bf16, so --dtype half. Text only, so the vision tower gets no memory budget.
cd /tmp/lae && export PATH=/tmp/lae/venv/bin:$PATH
start() { # gpu dir name port
  curl -sf localhost:$4/health >/dev/null && { echo "$3 already up"; return; }
  CUDA_VISIBLE_DEVICES=$1 nohup vllm serve models/$2 --served-model-name $3 --port $4 --dtype half \
    --max-model-len 10240 --gpu-memory-utilization 0.92 --max-num-seqs 16 --reasoning-parser qwen3 \
    --limit-mm-per-prompt '{"image":0,"video":0}' --enforce-eager > $3.log 2>&1 &
  echo "starting $3 on gpu $1"
}
start 0 Ornith-1.5-9B-AWQ-INT4 architect 8000
start 1 Qwen3.5-9B-AWQ-4bit puppet 8001
