# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Entropy-based Reward Manager for Scientific Idea Generation.

This manager implements the information-theoretic reward computation:
- R_fwd (Forward Consistency): log P(I_GT | M_GT, Z) 
- R_bwd (Backward Specificity): PMI(M_GT, Z) = log P(Z|M_GT) - log P(Z|∅)
- R_sem (Semantic Similarity): Placeholder for embedding-based similarity

The computation requires additional model forward passes which are handled
by integrating with the trainer's compute_log_prob infrastructure.
"""

import torch
import numpy as np
from collections import defaultdict
from typing import Optional, Dict, Any

from verl import DataProto
from verl.workers.reward_manager import register
from verl.utils.reward_score.entropy_idea_gen import parse_model_output


@register("entropy")
class EntropyRewardManager:
    """
    Reward manager for entropy-driven idea generation training.
    
    This manager computes three reward components:
    1. R_fwd: Forward consistency - how well does CoT explain the GT method
    2. R_bwd: Backward specificity - PMI between motivation and CoT
    3. R_sem: Semantic similarity (placeholder)
    
    The R_fwd and R_bwd computations require additional log-probability calculations
    that are coordinated with the trainer.
    """
    
    def __init__(
        self,
        tokenizer,
        num_examine: int = 1,
        compute_score=None,
        reward_fn_key: str = "data_source",
        # Reward weights
        alpha: float = 1.0,  # R_fwd weight
        beta: float = 0.5,   # R_bwd weight
        gamma: float = 0.0,  # R_sem weight (disabled by default)
        # Storage for computed log-probs
        **kwargs
    ):
        """
        Initialize the EntropyRewardManager.
        
        Args:
            tokenizer: Tokenizer for encoding/decoding text
            num_examine: Number of samples to print for examination
            compute_score: Optional custom score function (not used here)
            reward_fn_key: Key to identify data source
            alpha: Weight for R_fwd (forward consistency)
            beta: Weight for R_bwd (backward specificity / PMI)
            gamma: Weight for R_sem (semantic similarity)
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        
        # Reward weights
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Storage for intermediate computations
        # These will be populated by the trainer during additional forward passes
        self._fwd_logprobs: Optional[torch.Tensor] = None  # R_fwd log-probs
        self._z_logprob_with_m: Optional[torch.Tensor] = None  # log P(Z|M)
        self._z_logprob_without_m: Optional[torch.Tensor] = None  # log P(Z|∅)
        self._sem_scores: Optional[torch.Tensor] = None  # R_sem scores
        
    def set_fwd_logprobs(self, fwd_logprobs: torch.Tensor):
        """Set forward consistency log-probabilities computed by trainer."""
        self._fwd_logprobs = fwd_logprobs
        
    def set_bwd_logprobs(self, z_logprob_with_m: torch.Tensor, z_logprob_without_m: torch.Tensor):
        """Set backward specificity log-probabilities computed by trainer."""
        self._z_logprob_with_m = z_logprob_with_m
        self._z_logprob_without_m = z_logprob_without_m
        
    def set_sem_scores(self, sem_scores: torch.Tensor):
        """Set semantic similarity scores (placeholder for future)."""
        self._sem_scores = sem_scores
        
    def clear_cached_logprobs(self):
        """Clear cached log-probabilities after use."""
        self._fwd_logprobs = None
        self._z_logprob_with_m = None
        self._z_logprob_without_m = None
        self._sem_scores = None
    
    def __call__(self, data: DataProto, return_dict: bool = False):
        """
        Compute rewards for a batch of data.
        
        This method expects that the log-probabilities have been pre-computed
        and set via set_fwd_logprobs() and set_bwd_logprobs().
        
        Args:
            data: DataProto containing batch data with responses
            return_dict: If True, return dict with extra info
            
        Returns:
            reward_tensor or dict with reward_tensor and reward_extra_info
        """
        batch_size = len(data)
        
        # Initialize reward tensor (same shape as responses for token-level rewards)
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        
        already_printed = 0
        
        for i in range(batch_size):
            data_item = data[i]
            
            # Extract prompt and response info
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            
            attention_mask = data_item.batch["attention_mask"]
            valid_prompt_length = attention_mask[:prompt_length].sum().item()
            
            response_ids = data_item.batch["responses"]
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:int(valid_response_length)]
            
            # Decode response
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            # Parse response into CoT and Method
            cot_z, method_pred = parse_model_output(response_str)
            
            # Get ground truth
            ground_truth = data_item.non_tensor_batch.get("reward_model", {}).get("ground_truth", {})
            method_gt = ground_truth.get("method_gt", "")
            motivation_gt = ground_truth.get("motivation_gt", "")
            
            # ===== Compute R_fwd =====
            r_fwd = 0.0
            if self._fwd_logprobs is not None and i < len(self._fwd_logprobs):
                r_fwd = self._fwd_logprobs[i].item()
            
            # ===== Compute R_bwd (PMI) =====
            r_bwd = 0.0
            if (self._z_logprob_with_m is not None and 
                self._z_logprob_without_m is not None and 
                i < len(self._z_logprob_with_m)):
                # PMI = log P(Z|M) - log P(Z|∅)
                r_bwd = (self._z_logprob_with_m[i] - self._z_logprob_without_m[i]).item()
            
            # ===== Compute R_sem =====
            r_sem = 0.0
            if self._sem_scores is not None and i < len(self._sem_scores):
                r_sem = self._sem_scores[i].item()
            
            # ===== Total Reward =====
            total_reward = self.alpha * r_fwd + self.beta * r_bwd + self.gamma * r_sem
            
            # Place reward at the last valid response token position
            valid_response_length = int(valid_response_length)
            if valid_response_length > 0:
                reward_tensor[i, valid_response_length - 1] = total_reward
            
            # Store extra info
            reward_extra_info["r_fwd"].append(r_fwd)
            reward_extra_info["r_bwd"].append(r_bwd)
            reward_extra_info["r_sem"].append(r_sem)
            reward_extra_info["total_reward"].append(total_reward)
            reward_extra_info["has_cot"].append(len(cot_z) > 0)
            reward_extra_info["has_method"].append(len(method_pred) > 0)
            reward_extra_info["cot_length"].append(len(cot_z))
            reward_extra_info["method_length"].append(len(method_pred))
            
            # Print samples for examination
            if already_printed < self.num_examine:
                already_printed += 1
                print("=" * 80)
                print(f"[Sample {i}]")
                print(f"[Response (first 300 chars)] {response_str[:300]}...")
                print(f"[CoT length] {len(cot_z)}")
                print(f"[Method pred length] {len(method_pred)}")
                print(f"[Method GT length] {len(method_gt)}")
                print(f"[Rewards] R_fwd={r_fwd:.4f}, R_bwd={r_bwd:.4f}, R_sem={r_sem:.4f}")
                print(f"[Total] {total_reward:.4f} (alpha={self.alpha}, beta={self.beta}, gamma={self.gamma})")
                print("=" * 80)
        
        # Clear cached values after use
        self.clear_cached_logprobs()
        
        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": dict(reward_extra_info),
            }
        return reward_tensor
    
    def prepare_fwd_inputs(self, data: DataProto, tokenizer) -> Dict[str, Any]:
        """
        Prepare inputs for computing R_fwd log-probabilities.
        
        R_fwd = log P(I_GT | M_GT, Z)
        
        We need to construct inputs where:
        - Prefix: [Context + Motivation + CoT]
        - Target: [Method_GT]
        
        Args:
            data: DataProto with responses
            tokenizer: Tokenizer for encoding
            
        Returns:
            Dict containing input_ids, attention_mask, and target positions
        """
        batch_size = len(data)
        fwd_inputs = {
            "input_ids_list": [],
            "attention_mask_list": [],
            "target_start_positions": [],  # Where I_GT starts
            "target_lengths": [],  # Length of I_GT
        }
        
        for i in range(batch_size):
            data_item = data[i]
            
            # Get ground truth
            ground_truth = data_item.non_tensor_batch.get("reward_model", {}).get("ground_truth", {})
            method_gt = ground_truth.get("method_gt", "")
            motivation_gt = ground_truth.get("motivation_gt", "")
            context_raw = data_item.non_tensor_batch.get("extra_info", {}).get("context_raw", "")
            
            # Get generated CoT
            response_ids = data_item.batch["responses"]
            attention_mask = data_item.batch["attention_mask"]
            prompt_length = data_item.batch["prompts"].shape[-1]
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:int(valid_response_length)]
            response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            cot_z, _ = parse_model_output(response_str)
            
            # Construct the sequence: Context + Motivation + CoT + Method_GT
            # Note: This is a simplified construction; you may need to adjust based on your prompt format
            prefix_text = f"{context_raw}\n{motivation_gt}\n{cot_z}"
            target_text = method_gt
            
            # Tokenize
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=True)
            target_ids = tokenizer.encode(target_text, add_special_tokens=False)
            
            full_ids = prefix_ids + target_ids
            full_mask = [1] * len(full_ids)
            
            fwd_inputs["input_ids_list"].append(torch.tensor(full_ids))
            fwd_inputs["attention_mask_list"].append(torch.tensor(full_mask))
            fwd_inputs["target_start_positions"].append(len(prefix_ids))
            fwd_inputs["target_lengths"].append(len(target_ids))
        
        return fwd_inputs
    
    def prepare_bwd_inputs(self, data: DataProto, tokenizer) -> Dict[str, Any]:
        """
        Prepare inputs for computing R_bwd (PMI) log-probabilities.
        
        R_bwd = log P(Z | M_GT) - log P(Z | ∅)
        
        We need two forward passes:
        1. Full prompt (with motivation) + Z
        2. Empty prompt (without motivation) + Z
        
        Args:
            data: DataProto with responses
            tokenizer: Tokenizer for encoding
            
        Returns:
            Dict containing inputs for both conditions
        """
        batch_size = len(data)
        bwd_inputs = {
            # For log P(Z | M_GT) - use original prompt + response
            "with_m_input_ids": [],
            "with_m_attention_mask": [],
            "with_m_z_start_positions": [],
            "with_m_z_lengths": [],
            # For log P(Z | ∅) - use empty prompt + response  
            "without_m_input_ids": [],
            "without_m_attention_mask": [],
            "without_m_z_start_positions": [],
            "without_m_z_lengths": [],
        }
        
        for i in range(batch_size):
            data_item = data[i]
            
            # Get prompts and responses
            prompt_ids = data_item.batch["prompts"]
            response_ids = data_item.batch["responses"]
            attention_mask = data_item.batch["attention_mask"]
            
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = attention_mask[:prompt_length].sum().item()
            valid_prompt_ids = prompt_ids[-int(valid_prompt_length):]
            
            valid_response_length = attention_mask[prompt_length:].sum().item()
            valid_response_ids = response_ids[:int(valid_response_length)]
            
            # Parse response to get CoT portion
            response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            cot_z, method_pred = parse_model_output(response_str)
            
            # Encode just the CoT part
            cot_ids = tokenizer.encode(cot_z, add_special_tokens=False) if cot_z else []
            
            # ===== With Motivation (original prompt) =====
            # Full sequence: valid_prompt_ids + valid_response_ids
            with_m_ids = torch.cat([valid_prompt_ids, valid_response_ids])
            with_m_mask = torch.ones(len(with_m_ids))
            
            bwd_inputs["with_m_input_ids"].append(with_m_ids)
            bwd_inputs["with_m_attention_mask"].append(with_m_mask)
            bwd_inputs["with_m_z_start_positions"].append(int(valid_prompt_length))
            # Z length is the response length (we compute log-prob of entire response including CoT)
            bwd_inputs["with_m_z_lengths"].append(int(valid_response_length))
            
            # ===== Without Motivation (empty prompt) =====
            # Get empty prompt from data
            empty_prompt = data_item.non_tensor_batch.get("empty_prompt", None)
            
            if empty_prompt is not None:
                # Tokenize empty prompt
                if isinstance(empty_prompt, list):  # Chat format
                    empty_prompt_text = tokenizer.apply_chat_template(
                        empty_prompt, add_generation_prompt=True, tokenize=False
                    )
                else:
                    empty_prompt_text = str(empty_prompt)
                    
                empty_prompt_ids = tokenizer.encode(empty_prompt_text, add_special_tokens=True)
                empty_prompt_ids = torch.tensor(empty_prompt_ids)
            else:
                # Fallback: Use context-only portion (implementation depends on your prompt format)
                # For now, use first half of the prompt as approximation
                empty_prompt_ids = valid_prompt_ids[:int(len(valid_prompt_ids) * 0.5)]
            
            # Full sequence: empty_prompt_ids + valid_response_ids
            without_m_ids = torch.cat([empty_prompt_ids, valid_response_ids])
            without_m_mask = torch.ones(len(without_m_ids))
            
            bwd_inputs["without_m_input_ids"].append(without_m_ids)
            bwd_inputs["without_m_attention_mask"].append(without_m_mask)
            bwd_inputs["without_m_z_start_positions"].append(len(empty_prompt_ids))
            bwd_inputs["without_m_z_lengths"].append(int(valid_response_length))
        
        return bwd_inputs