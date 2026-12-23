#!/bin/bash
# E3 chain: warm start on GPU 1, then both RL arms side by side. Each stage writes checkpoints and a log.
cd /kaggle/working/lae
export HF_HUB_DISABLE_PROGRESS_BARS=1
wait_for() { until grep -q EXIT "$1" 2>/dev/null; do sleep 3; done; }
wait_for smoke.log
rm -f results/e3/sft.jsonl results/e3/rl_*.jsonl
CUDA_VISIBLE_DEVICES=1 python -m experiments.e3_rl sft --steps 300 > e3sft.log 2>&1; echo EXIT $? >> e3sft.log
grep -q "EXIT 0" e3sft.log || exit 1
CUDA_VISIBLE_DEVICES=1 python -m experiments.e3_rl eval --model sft --split dev --n 24 > e3eval_sft.log 2>&1; echo EXIT $? >> e3eval_sft.log
(CUDA_VISIBLE_DEVICES=1 python -m experiments.e3_rl rl --reward joint --steps 60 > e3joint.log 2>&1; echo EXIT $? >> e3joint.log) &
wait_for e2.log
nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 0 | xargs -r kill -9; sleep 5
CUDA_VISIBLE_DEVICES=0 python -m experiments.e3_rl rl --reward pred --steps 60 > e3pred.log 2>&1; echo EXIT $? >> e3pred.log
wait
