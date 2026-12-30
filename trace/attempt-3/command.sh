# working directory: ~/loro/repo on the TPU VM (checkout of 79d3c9c79d441fe30836e9eacdeb3af86f53bb12); launched by ~/loro/att_launch.sh 3 smoke 79d3c9c79d441fe30836e9eacdeb3af86f53bb12
cd ~/loro/repo && bash scripts/tpu/run_tpu.sh smoke
# ---- scripts/tpu/run_tpu.sh at that commit:
#!/bin/bash
# scripts/tpu/run_tpu.sh smoke|full : the command of scripts/loro_c4/llama_60m.sh on the TPU VM (per-device batch 128 x 4 accumulation, global 512; see SELECTION.md).
# smoke adds caps only: --num_training_steps 520 --eval_every 500. Run from the repository root of the TPU VM checkout.
TYPE=$1; cd "$(dirname "$0")/../.."; . ~/loro/venv/bin/activate
export PYTHONUNBUFFERED=1 TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=$HOME/loro/compile_cache; mkdir -p $HOME/loro/compile_cache
CAP=""; [ "$TYPE" = smoke ] && CAP="--num_training_steps 520 --eval_every 500"
rank=128; freq=500
set -x
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node 1 run_c4.py \
    --single_gpu \
    --model_config configs/llama_60m.json \
    --dtype bfloat16 \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 10000 \
    --save_every 1000 \
    --eval_every 1000 \
    --lr 0.01 \
    --scheduler "cosine_restart" \
    --warmup_steps 1000 \
    --min_lr_ratio 0.1 \
    --cosine_restart_freq $freq \
    --lr_adjust_steps -1000 \
    --weight_decay 0 \
    --optimizer loro_adamw \
    --loro_refresh all \
    --loro_refresh_freq $freq \
    --loro_scope all \
    --loro_init xavier \
    --loro_attn_rank $rank \
    --loro_mlp_rank $rank \
    --loro_type loro \
    --loro_freq $freq \
    --loro_lr_scaler -1 $CAP
