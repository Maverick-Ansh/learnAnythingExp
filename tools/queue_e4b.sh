#!/bin/bash
# After the `pred` arm and the warm-start evaluation leave GPU 0: serve the 9B Architect there and run E4b.
cd /kaggle/working/lae
until grep -q EXIT e3eval_pred.log 2>/dev/null; do sleep 5; done
sleep 20
until grep -q EXIT e3eval_sft.log 2>/dev/null; do sleep 5; done
sleep 5
cd /tmp/lae && export PATH=/tmp/lae/venv/bin:$PATH
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve models/Ornith-1.5-9B-AWQ-INT4 --served-model-name architect --port 8000 --dtype half \
  --max-model-len 10240 --gpu-memory-utilization 0.92 --max-num-seqs 16 --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enforce-eager > architect.log 2>&1 &
for i in $(seq 1 120); do curl -sf localhost:8000/health > /dev/null && break; sleep 5; done
cd /kaggle/working/lae
python -m experiments.e4b_invent > e4b.log 2>&1; echo EXIT $? >> e4b.log
