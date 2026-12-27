#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 4 ]]; then
    echo "Usage: bash scripts/finetune.sh MODEL VIDEO_ROOT ANNOTATIONS OUTPUT_DIR" >&2
    exit 2
fi
deepspeed --num_gpus "${GPUS:-8}" llava/train/train.py \
    --deepspeed scripts/zero3.json --model_name_or_path "$1" \
    --version qwen_1_5 --data_path "$3" --attn_implementation sdpa \
    --lora_enable False \
    --mm_tunable_parts mm_vision_tower,mm_mlp_adapter,mm_slowfast,mm_slowfast_projector,mm_language_model\
    --video_folder "$2" \
    --image_folder "$2" \
    --mm_vision_tower_lr 2e-6 \
    --vision_tower google/siglip-so400m-patch14-384 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio anyres_max_9 \
    --image_grid_pinpoints  "(1x1),...,(6x6)" \
    --mm_patch_merge_type spatial_unpad \
    --bf16 True \
    --output_dir "$4" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 5000 \
    --save_total_limit 4 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 32768 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none
