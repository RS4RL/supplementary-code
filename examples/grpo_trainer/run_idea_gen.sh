#!/bin/bash
# IdeaGen PPO/GRPO Training for Scientific Idea Generation
# 
# This script runs the MoRI RL training for idea generation.
# The reward function consists of:
# - R_EAIG: Entropy-Aware Information Gain (focuses on high-entropy tokens)
# - R_sem: Contrastive semantic gain (Gen vs GT similarity minus baseline)
#
# R_total = format_indicator × length_penalty × (w1 × R_EAIG + w2 × R_sem)
#
# Data format requirements:
# - prompt: Full prompt with Context + Motivation (chat format)
# - reward_model.ground_truth.method_gt: Ground truth method description

set -x

# export NCCL_NVLS_ENABLE=0
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

# ===== Configuration =====
# Model path
MODEL_PATH="${MODEL_PATH:-/path/to/your/model}"

# Data paths (parquet format)
TRAIN_DATA="${TRAIN_DATA:-/path/to/train_data.parquet}"
VAL_DATA="${VAL_DATA:-/path/to/val_data.parquet}"

# Training settings
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-5000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-5000}"

# Clipping ratios for PPO/GRPO
CLIP_RATIO_LOW="${CLIP_RATIO_LOW:-0.2}"
CLIP_RATIO_HIGH="${CLIP_RATIO_HIGH:-0.28}"

# GRPO settings
ROLLOUT_N="${ROLLOUT_N:-16}"  # Number of samples per prompt for GRPO
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-4}"
PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-2}"


# ===== EAIG: Entropy-Aware Information Gain =====
# Focus on high-entropy (innovation) tokens for IG computation
USE_EAIG="${USE_EAIG:-true}"              # Enable EAIG
EAIG_WEIGHT="${EAIG_WEIGHT:-0.3}"         # α weight for EAIG
EAIG_TOP_P_RATIO="${EAIG_TOP_P_RATIO:-0.25}"  # Top 25% high-entropy tokens

# EAIG Reward Shaping
USE_EAIG_SHAPING="${USE_EAIG_SHAPING:-true}"  # Enable EAIG piecewise shaping

# EAIG Visualization
EAIG_SAVE_VIZ="${EAIG_SAVE_VIZ:-true}"    # Save entropy heatmap
EAIG_VIZ_FREQ="${EAIG_VIZ_FREQ:-20}"      # Save every N steps
EAIG_VIZ_DIR="${EAIG_VIZ_DIR:-./entropy_viz}"  # Directory for visualizations

# ===== CoT Length Anchoring (Anti-Length-Bias) =====
# Prevents CoT length from decreasing during training
USE_LENGTH_ANCHOR="${USE_LENGTH_ANCHOR:-true}"       # Enable length anchoring
LENGTH_ANCHOR_LAMBDA="${LENGTH_ANCHOR_LAMBDA:-0.5}"  # Shortfall penalty strength

# ===== Semantic Reward Shaping =====
# Piecewise reward shaping for semantic gain
SEMANTIC_WEIGHT="${SEMANTIC_WEIGHT:-0.7}"  # β weight for semantic
USE_SEMANTIC_SHAPING="${USE_SEMANTIC_SHAPING:-true}"  # Enable piecewise shaping

# ===== Semantic Similarity Settings (via API) =====
# Uses remote embedding API for semantic similarity reward
USE_SEMANTIC_SIMILARITY="${USE_SEMANTIC_SIMILARITY:-true}"
EMBEDDING_API_URL="${EMBEDDING_API_URL:-http://127.0.0.1:30015/v1/embeddings}"

# ===== Contrastive Semantic Gain Settings =====
# New reward design: focus on Method Overview and compute contrastive gain
USE_OVERVIEW_ONLY="${USE_OVERVIEW_ONLY:-true}"           # Only use Overview paragraph for R_sem
USE_CONTRASTIVE_GAIN="${USE_CONTRASTIVE_GAIN:-true}"     # Subtract baseline (Prompt-GT similarity)

# ===== Format Check Settings =====
USE_FORMAT_PENALTY="${USE_FORMAT_PENALTY:-true}"  # Enable format check (no ## in CoT)



# ===== Rollout Example Logging =====
# Log sample rollouts for debugging and monitoring training dynamics
LOG_ROLLOUT_EXAMPLES="${LOG_ROLLOUT_EXAMPLES:-true}"    # Enable rollout logging
LOG_ROLLOUT_FREQ="${LOG_ROLLOUT_FREQ:-2}"               # Log every N steps
LOG_ROLLOUT_N_EXAMPLES="${LOG_ROLLOUT_N_EXAMPLES:-2}"   # Number of examples to log (top + bottom)

# Training resources
N_GPUS="${N_GPUS:-8}"
N_NODES="${N_NODES:-1}"
TP_SIZE="${TP_SIZE:-1}"  # Tensor parallel size for rollout

# Experiment tracking
PROJECT_NAME="${PROJECT_NAME:-idea_gen}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-idea_gen_semantic_${SEMANTIC_WEIGHT}_eaig_${EAIG_WEIGHT}}"

LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"



# ===== Run Training =====
# Use main_idea_gen which supports IdeaGenTrainer for EAIG rewards
python3 -u -m verl.trainer.main_idea_gen \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.reward_fn_key='data_source' \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.optim.warmup_style=cosine \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=$LOSS_AGG_MODE \
    actor_rollout_ref.actor.clip_ratio_low=$CLIP_RATIO_LOW \
    actor_rollout_ref.actor.clip_ratio_high=$CLIP_RATIO_HIGH \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP_SIZE \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    reward_model.enable=False \
    reward_model.reward_manager=entropy \
    +reward_model.reward_kwargs.use_eaig=$USE_EAIG \
    +reward_model.reward_kwargs.eaig_weight=$EAIG_WEIGHT \
    +reward_model.reward_kwargs.eaig_top_p_ratio=$EAIG_TOP_P_RATIO \
    +reward_model.reward_kwargs.use_eaig_shaping=$USE_EAIG_SHAPING \
    +reward_model.reward_kwargs.eaig_save_viz=$EAIG_SAVE_VIZ \
    +reward_model.reward_kwargs.eaig_viz_freq=$EAIG_VIZ_FREQ \
    +reward_model.reward_kwargs.eaig_viz_dir=$EAIG_VIZ_DIR \
    +reward_model.reward_kwargs.use_length_anchor=$USE_LENGTH_ANCHOR \
    +reward_model.reward_kwargs.length_anchor_lambda=$LENGTH_ANCHOR_LAMBDA \
    +reward_model.reward_kwargs.semantic_weight=$SEMANTIC_WEIGHT \
    +reward_model.reward_kwargs.use_semantic_shaping=$USE_SEMANTIC_SHAPING \
    +reward_model.reward_kwargs.use_semantic_similarity=$USE_SEMANTIC_SIMILARITY \
    +reward_model.reward_kwargs.embedding_api_url=$EMBEDDING_API_URL \
    +reward_model.reward_kwargs.use_overview_only=$USE_OVERVIEW_ONLY \
    +reward_model.reward_kwargs.use_contrastive_gain=$USE_CONTRASTIVE_GAIN \
    +reward_model.reward_kwargs.use_format_penalty=$USE_FORMAT_PENALTY \
    +reward_model.reward_kwargs.log_rollout_examples=$LOG_ROLLOUT_EXAMPLES \
    +reward_model.reward_kwargs.log_rollout_freq=$LOG_ROLLOUT_FREQ \
    +reward_model.reward_kwargs.log_rollout_n_examples=$LOG_ROLLOUT_N_EXAMPLES \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=$N_NODES \
    trainer.save_freq=100 \
    trainer.test_freq=2000 \
    trainer.total_epochs=2 \
    trainer.rollout_data_dir="${OUTPUT_DIR:-./output}/${EXPERIMENT_NAME}/rollout_data" \
    trainer.default_local_dir="${OUTPUT_DIR:-./output}/${EXPERIMENT_NAME}"
    "$@"