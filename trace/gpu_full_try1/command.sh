# GPU VM issta-g2, working directory ~/loro/LORO-main (upstream clone @ 4da57b6a58217906f1750f0c8e5e892df66e260d, unmodified); venv ~/loro/venv (Python 3.8, requirements.txt)
# launched as: bash ~/loro/run_gpu.sh full_try1
#!/bin/bash
# run_gpu.sh smoke|full : ORIGINAL code (LORO-main @ 4da57b6), command of scripts/loro_c4/llama_60m.sh; smoke adds caps only
TYPE=$1; cd ~/loro/LORO-main; . ~/loro/venv/bin/activate
export PYTHONUNBUFFERED=1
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
