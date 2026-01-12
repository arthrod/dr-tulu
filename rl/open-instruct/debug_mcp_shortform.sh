#!/bin/bash
# Debug script for MCP connection issues with shortform training

model_path=Qwen/Qwen3-0.6B
dataset_list="rl-research/verifiable_synthetic_o3_verified_training 1.0"
exp_name="debug-mcp-shortform"

export MCP_MAX_CONCURRENT_CALLS=32
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export RUBRIC_JUDGE_MODEL=gpt-4.1-mini
export MCP_CACHE_DIR=.cache-debug-${RANDOM}
export MCP_TRANSPORT_PORT=8003

uv run --extra compile python open_instruct/grpo_fast.py \
        --exp_name ${exp_name} \
        --wandb_project_name rl-rag \
        --beta 0.001 \
        --num_samples_per_prompt_rollout 2 \
        --num_unique_prompts_rollout 2 \
        --num_mini_batches 1 \
        --num_epochs 1 \
        --learning_rate 5e-7 \
        --per_device_train_batch_size 1 \
        --output_dir output \
        --kl_estimator kl3 \
        --dataset_mixer_list ${dataset_list} \
        --dataset_mixer_list_splits train_hard \
        --dataset_mixer_eval_list rl-research/verifiable_synthetic_o3_verified_training 4 \
        --dataset_mixer_eval_list_splits train_hard \
        --apply_adaptive_rubric_reward false \
        --normalize_rubric_scores false \
        --max_token_length 10240 \
        --max_prompt_token_length 2048 \
        --response_length 16384 \
        --pack_length 18500 \
        --model_name_or_path ${model_path} \
        --non_stop_penalty False \
        --non_stop_penalty_value 0.0 \
        --temperature 1.0 \
        --ground_truths_key ground_truth \
        --sft_messages_key messages \
        --total_episodes 20 \
        --deepspeed_stage 3 \
        --num_learners_per_node 1 \
        --vllm_num_engines 1 \
        --single_gpu_mode True \
        --vllm_gpu_memory_utilization 0.3 \
        --vllm_sync_backend gloo \
        --vllm_tensor_parallel_size 1 \
        --lr_scheduler_type constant \
        --apply_verifiable_reward true \
        --seed 1 \
        --num_evals 500 \
        --save_freq 50 \
        --try_launch_beaker_eval_jobs_on_weka False \
        --gradient_checkpointing \
        --max_tool_calls 10 \
        --only_reward_good_outputs False \
        --tools mcp \
        --mcp_parser_name v20250824 \
        --system_prompt_file open_instruct/search_utils/system_prompts/unified_tool_calling_v20250907.yaml  \
        --mcp_tool_names 'snippet_search,google_search,browse_webpage' \
        --mcp_server_command "uv run python -m dr_agent.mcp_backend.main --transport http --port 8003 --host 0.0.0.0 --path /mcp"
