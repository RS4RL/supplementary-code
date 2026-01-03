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
Entropy-based reward functions for scientific idea generation.

This module implements the reward computation based on information-theoretic principles:
- R_fwd (Forward Consistency): Measures how well the CoT explains the GT method
- R_bwd (Backward Specificity): Measures the PMI between motivation and CoT
- R_sem (Semantic Similarity): Placeholder for embedding-based similarity
"""

import re
from typing import Tuple, Optional


def parse_model_output(response_str: str) -> Tuple[str, str]:
    """
    Parse model output into CoT (Z) and Method (I_pred).
    
    Expected format:
    ```
    <think>
    ... thinking content ...
    </think>
    
    ## Method
    ... method content ...
    ```
    
    Args:
        response_str: The full model response string
        
    Returns:
        Tuple of (cot_content, method_content)
    """
    cot = ""
    method = ""
    
    # Try to find </think> marker
    think_end_match = re.search(r'</think>', response_str, re.IGNORECASE)
    
    if think_end_match:
        # Extract CoT: everything before </think>
        cot_part = response_str[:think_end_match.start()]
        
        # Check if there's a <think> tag at the beginning
        think_start_match = re.search(r'<think>', cot_part, re.IGNORECASE)
        if think_start_match:
            cot = cot_part[think_start_match.end():].strip()
        else:
            # No <think> tag, the CoT starts from the beginning
            cot = cot_part.strip()
        
        # Extract Method: everything after </think>
        method_part = response_str[think_end_match.end():]
        
        # Try to find ## Method header
        method_header_match = re.search(r'##\s*Method', method_part, re.IGNORECASE)
        if method_header_match:
            method = method_part[method_header_match.end():].strip()
        else:
            # No ## Method header, use everything after </think>
            method = method_part.strip()
    else:
        # No </think> marker, try to find ## Method directly
        method_header_match = re.search(r'##\s*Method', response_str, re.IGNORECASE)
        if method_header_match:
            cot = response_str[:method_header_match.start()].strip()
            method = response_str[method_header_match.end():].strip()
        else:
            # Cannot parse, treat entire response as method
            method = response_str.strip()
    
    return cot, method


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: dict,
    extra_info: Optional[dict] = None,
    model_logprobs: Optional[dict] = None,
    **kwargs
) -> dict:
    """
    Compute entropy-driven reward for idea generation.
    
    This is a simplified version that returns structure for the RewardManager.
    The actual log-probability computations happen in the RewardManager.
    
    Args:
        data_source: Source identifier (should be 'entropy_idea_gen')
        solution_str: Model's generated response
        ground_truth: Dict containing 'method_gt' and 'motivation_gt'
        extra_info: Additional info dict
        model_logprobs: Pre-computed log probabilities from RewardManager
        
    Returns:
        dict: {
            'score': float,      # Total weighted reward
            'r_fwd': float,      # Forward consistency score  
            'r_bwd': float,      # Backward specificity (PMI)
            'r_sem': float,      # Semantic similarity (placeholder)
            'cot': str,          # Parsed CoT
            'method_pred': str,  # Parsed predicted method
            'has_cot': bool,
            'has_method': bool,
        }
    """
    # Parse output
    cot_z, method_pred = parse_model_output(solution_str)
    method_gt = ground_truth.get('method_gt', '')
    motivation_gt = ground_truth.get('motivation_gt', '')
    
    # Initialize rewards
    r_fwd = 0.0
    r_bwd = 0.0
    r_sem = 0.0
    
    # ===== R_fwd: Forward Consistency =====
    # log P(I_GT | M_GT, Z) - computed externally via model forward
    if model_logprobs and 'fwd_logprob' in model_logprobs:
        r_fwd = model_logprobs['fwd_logprob']
    
    # ===== R_bwd: Backward Specificity (PMI) =====
    # PMI = log P(Z | M_GT) - log P(Z | empty)
    if model_logprobs:
        z_logprob_with_m = model_logprobs.get('z_logprob_with_m', 0.0)
        z_logprob_without_m = model_logprobs.get('z_logprob_without_m', 0.0)
        r_bwd = z_logprob_with_m - z_logprob_without_m
    
    # ===== R_sem: Semantic Similarity =====
    # Placeholder - will be computed via external embedding service
    if model_logprobs and 'sem_score' in model_logprobs:
        r_sem = model_logprobs['sem_score']
    
    # Default weights (can be overridden in RewardManager)
    alpha = kwargs.get('alpha', 1.0)
    beta = kwargs.get('beta', 0.5)
    gamma = kwargs.get('gamma', 0.0)  # R_sem disabled by default
    
    # Weighted sum
    total_score = alpha * r_fwd + beta * r_bwd + gamma * r_sem
    
    return {
        'score': total_score,
        'r_fwd': r_fwd,
        'r_bwd': r_bwd,
        'r_sem': r_sem,
        'cot': cot_z,
        'method_pred': method_pred,
        'has_cot': len(cot_z) > 0,
        'has_method': len(method_pred) > 0,
    }