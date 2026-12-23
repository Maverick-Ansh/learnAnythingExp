# E3d on GPU 1: RL from the warm start that reads evidence.
cd /kaggle/working/lae
export HF_HUB_DISABLE_PROGRESS_BARS=1 LAE_EXPLORER=seek_on CUDA_VISIBLE_DEVICES=1
python -m experiments.e3_rl data3 --n 600 > e3d_data.log 2>&1; echo EXIT $? >> e3d_data.log
for r in joint pred; do
  python -m experiments.e3_rl rl --model sft2 --reward $r --steps 60 > e3d_$r.log 2>&1; echo EXIT $? >> e3d_$r.log
  python -m experiments.e3_rl eval --model ${r}0_sft2 --split dev2 > e3d_eval_$r.log 2>&1; echo EXIT $? >> e3d_eval_$r.log
done
