#!/bin/bash
# E3, second start: exhaustive reward probes. Arms run from the same warm start; dev scoring after each.
cd /kaggle/working/lae
export HF_HUB_DISABLE_PROGRESS_BARS=1
arm() { # gpu reward
  CUDA_VISIBLE_DEVICES=$1 python -m experiments.e3_rl rl --reward $2 --steps 60 > e3$2.log 2>&1; echo EXIT $? >> e3$2.log
  CUDA_VISIBLE_DEVICES=$1 python -m experiments.e3_rl eval --model ${2}0 --split dev > e3eval_$2.log 2>&1; echo EXIT $? >> e3eval_$2.log
}
rm -f results/e3/rl_joint0.jsonl results/e3/rl_pred0.jsonl e3joint.log e3pred.log
(arm 0 pred; CUDA_VISIBLE_DEVICES=0 python -m experiments.e3_rl eval --model sft --split dev > e3eval_sft.log 2>&1; echo EXIT $? >> e3eval_sft.log) &
(arm 1 joint; arm 1 pred3) &
wait
echo ALLDONE > e3queue.done
