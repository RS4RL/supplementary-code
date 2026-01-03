#!/bin/bash
# Confidence-based Reward Training Script
# This script demonstrates how to use confidence-based rewards for text generation tasks
# where models generate with thinking process: <think>...</think>\n answer

set -x

export CUDA_VISIBLE_DEVICES=4,5,6,7

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/home/cygu/data/inno/inno_think.parquet \
    data.val_files=/home/cygu/data/inno/inno_think.parquet \
    data.train_batch_size=4 \
    data.max_prompt_length=8192 \
    data.max_response_length=12288 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/home/cygu/models/sft/qwen3-8b-sft \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","swanlab"]' \
    trainer.project_name='confidence_reward_training' \
    trainer.experiment_name='thinking_text_generation' \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=10000 \
    trainer.test_freq=10000 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    reward_model.enable=False \
    +reward_model.use_confidence_reward=True \
    +reward_model.custom_reward_function.path='/home/cygu/examples/confidence_reward_example.py' \
    +reward_model.custom_reward_function.name='confidence_reward_compute_score' \
    reward_model.reward_manager='naive' \
    +reward_model.shaping_config.metric='avg_token_prob' \
    +reward_model.shaping_config.scale=1.0 \
    +reward_model.shaping_config.offset=0.0 \
    +reward_model.shaping_config.clip_min=0.0 \
    +reward_model.shaping_config.clip_max=1.0