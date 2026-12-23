# E3c on GPU 1: new logs -> first warm start re-read on them -> second warm start -> its evaluation.
cd /kaggle/working/lae
export HF_HUB_DISABLE_PROGRESS_BARS=1 LAE_EXPLORER=seek_on CUDA_VISIBLE_DEVICES=1
rm -f results/e3/train2.* results/e3/sft2.jsonl
(CUDA_VISIBLE_DEVICES= python -m experiments.e3_rl data2 --n 3000 > e3data2.log 2>&1; echo EXIT $? >> e3data2.log) &
python -m experiments.e3_rl eval --model sft --split dev2 > e3c_eval_sft.log 2>&1; echo EXIT $? >> e3c_eval_sft.log
python -m experiments.e3_rl sft2 --steps 1500 > e3c_sft2.log 2>&1; echo EXIT $? >> e3c_sft2.log
python -m experiments.e3_rl eval --model sft2 --split dev2 > e3c_eval_sft2.log 2>&1; echo EXIT $? >> e3c_eval_sft2.log
