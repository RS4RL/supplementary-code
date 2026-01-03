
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
Entropy-based GRPO Trainer for Scientific Idea Generation.

===================================================================================
REWARD FORMULA
===================================================================================

R_total = 1[valid_format] × α(z) × (w1 × R_EAIG + w2 × R_sem)

Where:
- 1[valid_format]: Format check indicator (1 if valid, 0 otherwise)
- α(z): Length anchoring penalty to prevent CoT shortening
- R_EAIG: Entropy-Aware Information Gain (focuses on high-entropy tokens)
- R_sem: Contrastive semantic gain = ReLU(Sim(Gen, GT) - Sim(Prompt, GT))

For comparison (logged but not used in reward):
- R_fwd = Information Gain = CoTLogP - BaseLogP (IG without entropy masking)

===================================================================================
KEY DESIGN: Modifying the Training Loop
===================================================================================

The standard verl training flow is:
  generate → reward_fn → old_log_prob → ref_log_prob → advantage → update

For entropy rewards, we need:
  generate → old_log_prob → [EXTRA: fwd_log_prob, base_fwd_log_prob] → 
  reward_fn (uses log_probs) → advantage → update

We achieve this by:
1. Subclassing RayPPOTrainer
2. Overriding the fit() method to add extra log_prob computations
3. Passing the computed log_probs to the reward manager via batch data

===================================================================================
"""

import json
import math
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint
from typing import Optional, Dict, Any, Tuple

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from tqdm import tqdm
from tensordict import TensorDict

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    ResourcePoolManager,
    Role,
    WorkerType,
    compute_response_mask,
    compute_advantage,
    apply_kl_penalty,
)
from verl.trainer.ppo.core_algos import agg_loss, AdvantageEstimator
from verl.trainer.ppo.reward import compute_reward
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.reward_score.entropy_idea_gen import parse_model_output


class IdeaGenTrainer(RayPPOTrainer):
    """
    GRPO Trainer with Entropy-Aware Information Gain (EAIG) reward computation.
    
    This trainer extends RayPPOTrainer to add:
    1. Additional forward passes for computing Information Gain (CoTLogP - BaseLogP)
    2. EAIG computation focusing on high-entropy (uncertain) tokens
    3. Contrastive semantic similarity reward
    """
    
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager: ResourcePoolManager,
        **kwargs
    ):
        """
        Initialize the entropy-based GRPO trainer.
        
        Args:
            config: Training configuration
            tokenizer: Tokenizer for encoding/decoding
            role_worker_mapping: Mapping from roles to worker classes
            resource_pool_manager: Resource pool manager
            **kwargs: Additional arguments
        """
        super().__init__(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            **kwargs
        )
        
        # Extract entropy reward config
        reward_kwargs = self.config.reward_model.get('reward_kwargs', {})
        
        # Check if entropy reward is enabled
        self.use_entropy_reward = self.config.reward_model.get('reward_manager', 'naive') == 'entropy'
        
        # Use reference policy (frozen initial model) for stable BaseLogP computation
        # This reuses the ref_policy already loaded for KL penalty, no extra memory cost
        self.use_ref_for_base = True  # Always use ref_policy for BaseLogP
        self.global_step = 0
        
        # ===== EAIG: Entropy-Aware Information Gain =====
        # Use token-level entropy masking to focus on high-entropy (innovation) tokens
        self.use_eaig = reward_kwargs.get('use_eaig', True)
        self.eaig_weight = reward_kwargs.get('eaig_weight', 0.4)  # α weight for EAIG
        self.eaig_top_p_ratio = reward_kwargs.get('eaig_top_p_ratio', 0.20)  # Top 20% high-uncertainty tokens
        
        # EAIG Reward Shaping
        self.use_eaig_shaping = reward_kwargs.get('use_eaig_shaping', True)
        # Updated thresholds based on observed EAIG distribution (mean~1.5, range [0, 2.5])
        # Goal: initial shaped reward should be moderate (~0.5) to leave room for improvement
        # New thresholds: [<1.0] → 0, [1.0-1.5] → 0.5, [1.5-2.0] → 0.8, [>2.0] → 1.0
        self.eaig_shape_thresholds = reward_kwargs.get('eaig_shape_thresholds', [1.0, 1.5, 2.0])
        self.eaig_shape_rewards = reward_kwargs.get('eaig_shape_rewards', [0.0, 0.5, 0.8, 1.0])
        
        # EAIG Visualization
        self.eaig_save_viz = reward_kwargs.get('eaig_save_viz', True)  # Save entropy heatmap
        self.eaig_viz_freq = reward_kwargs.get('eaig_viz_freq', 10)  # Save every N steps
        self.eaig_viz_dir = reward_kwargs.get('eaig_viz_dir', './entropy_viz')  # Directory for visualizations
        
        # ===== CoT Length Anchoring (Anti-Length-Bias) =====
        # Prevents CoT length from decreasing during training due to EAIG's mean-based bias
        # Target length will be auto-set to average CoT length from first batch if not specified
        self.use_length_anchor = reward_kwargs.get('use_length_anchor', True)
        self.target_cot_length = reward_kwargs.get('target_cot_length', None)  # Auto-set if None
        self.length_anchor_lambda = reward_kwargs.get('length_anchor_lambda', 0.5)  # Shortfall penalty strength
        self._length_anchor_initialized = False  # Flag for auto-initialization
        
        # ===== Semantic Reward Shaping =====
        # Piecewise reward shaping for semantic gain
        self.semantic_weight = reward_kwargs.get('semantic_weight', 0.6)  # β weight for semantic
        self.use_semantic_shaping = reward_kwargs.get('use_semantic_shaping', True)
        # Shaping thresholds: [0.01-0.05] → 0.5, [0.05-0.1] → 0.8, [>0.1] → 1.0
        self.semantic_shape_thresholds = [0.01, 0.05, 0.1]  # Gain thresholds
        self.semantic_shape_rewards = [0.0, 0.5, 0.8, 1.0]  # Corresponding rewards
        
        # ===== Semantic Similarity Reward via API =====
        # Uses remote embedding API (e.g., TEI - Text Embeddings Inference) for semantic similarity
        self.use_semantic_similarity = reward_kwargs.get('use_semantic_similarity', True)
        self.embedding_api_url = reward_kwargs.get('embedding_api_url', 'http://localhost:30015/v1/embeddings')
        
        # ===== Contrastive Semantic Gain Settings =====
        # New reward design: focus on Method Overview and compute contrastive gain
        # NOTE: use_overview_only ONLY affects Semantic Reward (R_sem)
        # EAIG always uses the FULL Method to evaluate uncertainty across all tokens
        self.use_overview_only = reward_kwargs.get('use_overview_only', True)  # Only use Overview for R_sem (not EAIG)
        self.use_contrastive_gain = reward_kwargs.get('use_contrastive_gain', True)  # Subtract baseline from Prompt
        
        # ===== Format Check Settings =====
        # Check CoT format - only samples with valid format (no ## or ###) receive rewards
        self.use_format_penalty = reward_kwargs.get('use_format_penalty', True)  # Enable format check
        
        # ===== Rollout Example Logging =====
        # Log sample rollouts for debugging and monitoring training dynamics
        self.log_rollout_examples = reward_kwargs.get('log_rollout_examples', True)
        self.log_rollout_freq = reward_kwargs.get('log_rollout_freq', 1)  # Log every N steps
        self.log_rollout_n_examples = reward_kwargs.get('log_rollout_n_examples', 2)  # Number of examples to log
        
        print(f"[IdeaGenTrainer] Initialized with:")
        print(f"  - use_entropy_reward: {self.use_entropy_reward}")
        print(f"  - use_ref_for_base: {self.use_ref_for_base}")
        
        # Print EAIG config
        print(f"  - use_eaig: {self.use_eaig}")
        if self.use_eaig:
            print(f"    - eaig_weight: {self.eaig_weight}")
            print(f"    - eaig_top_p_ratio: {self.eaig_top_p_ratio}")
            print(f"    - eaig_save_viz: {self.eaig_save_viz} (freq={self.eaig_viz_freq})")
        
        # Print semantic shaping config
        print(f"  - semantic_weight: {self.semantic_weight}")
        print(f"  - use_semantic_shaping: {self.use_semantic_shaping}")
        
        # Print semantic similarity config
        print(f"  - use_semantic_similarity: {self.use_semantic_similarity}")
        
        # Print length anchoring config
        if self.use_length_anchor:
            print(f"[IdeaGenTrainer] Length anchoring enabled: lambda={self.length_anchor_lambda}, target={self.target_cot_length or 'auto'}")
    
    def _load_embedding_model(self):
        """
        Verify the embedding API is accessible and detect the API format.
        
        Supports two API formats:
        - OpenAI compatible (SGLang): uses 'input' field, endpoint /v1/embeddings
        - TEI (HuggingFace): uses 'inputs' field, endpoint /embed
        """
        if not self.use_semantic_similarity:
            return
        
        # Skip if already verified
        if hasattr(self, '_embedding_api_verified') and self._embedding_api_verified:
            return
        
        try:
            import requests
            
            print(f"[SemanticSim] Using embedding API: {self.embedding_api_url}")
            
            # Detect API format based on URL
            is_openai_format = '/v1/' in self.embedding_api_url
            self._embedding_api_openai_format = is_openai_format
            
            # Test the API with a simple request
            if is_openai_format:
                # OpenAI compatible format (SGLang)
                test_payload = {"input": ["test"], "model": "default"}
            else:
                # TEI format
                test_payload = {"inputs": ["test"]}
            
            response = requests.post(
                self.embedding_api_url,
                json=test_payload,
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            
            if response.status_code == 200:
                self._embedding_api_verified = True
                format_name = "OpenAI-compatible" if is_openai_format else "TEI"
                print(f"[SemanticSim] ✅ Embedding API is accessible ({format_name} format)")
            else:
                print(f"[SemanticSim] ⚠️ API returned status {response.status_code}: {response.text}")
                self.use_semantic_similarity = False
                
        except Exception as e:
            print(f"[SemanticSim] ❌ Cannot connect to embedding API: {e}")
            print("[SemanticSim] Make sure the embedding service is running.")
            self.use_semantic_similarity = False
    
    def _get_embeddings_from_api(self, texts: list) -> np.ndarray:
        """
        Get embeddings from the remote API.
        
        Supports both OpenAI-compatible and TEI API formats.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            numpy array of shape [len(texts), embedding_dim]
        """
        import requests
        
        try:
            # Choose payload format based on detected API type
            is_openai_format = getattr(self, '_embedding_api_openai_format', '/v1/' in self.embedding_api_url)
            
            if is_openai_format:
                # OpenAI compatible format (SGLang, vLLM, etc.)
                payload = {"input": texts, "model": "default"}
            else:
                # TEI format
                payload = {"inputs": texts}
            
            response = requests.post(
                self.embedding_api_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=120  # Longer timeout for batch processing
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Parse response based on format
                if is_openai_format:
                    # OpenAI format: {"data": [{"embedding": [...], "index": 0}, ...]}
                    embeddings = [item["embedding"] for item in sorted(result["data"], key=lambda x: x["index"])]
                else:
                    # TEI format: [[...], [...], ...]
                    embeddings = result
                
                return np.array(embeddings)
            else:
                print(f"[SemanticSim] API error: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            print(f"[SemanticSim] Error calling API: {e}")
            return None
    
    def _compute_semantic_similarity(self, pred_texts: list, gt_texts: list) -> torch.Tensor:
        """
        Compute semantic similarity between predicted and ground truth texts.
        
        Uses remote embedding API (TEI) to get embeddings, then computes cosine similarity.
        
        Args:
            pred_texts: List of predicted method/output texts
            gt_texts: List of ground truth method/output texts
            
        Returns:
            [batch_size] tensor of similarity scores in [0, 1]
        """
        if not self.use_semantic_similarity:
            return torch.zeros(len(pred_texts))
        
        batch_size = len(pred_texts)
        similarities = torch.zeros(batch_size)
        
        try:
            # Filter out empty/invalid texts
            valid_indices = []
            valid_preds = []
            valid_gts = []
            
            for i, (pred, gt) in enumerate(zip(pred_texts, gt_texts)):
                pred_clean = pred.strip() if pred else ""
                gt_clean = gt.strip() if gt else ""
                
                if pred_clean and gt_clean:
                    valid_indices.append(i)
                    valid_preds.append(pred_clean)
                    valid_gts.append(gt_clean)
            
            if not valid_indices:
                return similarities
            
            # Get embeddings from API
            pred_embeddings = self._get_embeddings_from_api(valid_preds)
            gt_embeddings = self._get_embeddings_from_api(valid_gts)
            
            if pred_embeddings is None or gt_embeddings is None:
                print("[SemanticSim] ⚠️ Failed to get embeddings, returning zeros")
                return similarities
            
            # Convert to tensors and compute cosine similarity
            pred_tensor = torch.tensor(pred_embeddings, dtype=torch.float32)
            gt_tensor = torch.tensor(gt_embeddings, dtype=torch.float32)
            
            # Normalize embeddings
            pred_norm = torch.nn.functional.normalize(pred_tensor, p=2, dim=1)
            gt_norm = torch.nn.functional.normalize(gt_tensor, p=2, dim=1)
            
            # Cosine similarity for each pair
            cos_sim = (pred_norm * gt_norm).sum(dim=1)
            
            # Map from [-1, 1] to [0, 1]
            cos_sim_normalized = (cos_sim + 1) / 2
            
            # Fill back into result tensor
            for idx, sim in zip(valid_indices, cos_sim_normalized):
                similarities[idx] = sim.item()
            
            print(f"[SemanticSim] Computed {len(valid_indices)} valid pairs, mean={similarities[valid_indices].mean().item():.4f}")
            
        except Exception as e:
            print(f"[SemanticSim] Error computing similarity: {e}")
            import traceback
            traceback.print_exc()
        
        return similarities
    
    def _extract_method_parts(self, method_text: str, debug: bool = False) -> tuple:
        """
        Extract Overview (first paragraph) and Details (remaining content) from Method text.
        
        Expected format:
            ## Method
            [Overview - first paragraph before any ### subsection]
            
            ### [Subsection 1]
            [Details content]
            
            ### [Subsection 2]
            [More details]
            ...
        
        Args:
            method_text: The full Method section text
            debug: If True, print extraction results
            
        Returns:
            Tuple of (overview, details) where:
            - overview: First paragraph content (before first ###)
            - details: All content after first ### (all subsections combined)
        """
        if not method_text or not method_text.strip():
            return "", ""
        
        text = method_text.strip()
        
        # Remove the "## Method" header if present
        if text.lower().startswith("## method"):
            text = text[len("## method"):].strip()
        
        # Find the first "### " marker (with space to avoid matching ####)
        split_pos = text.find("### ")
        
        if split_pos == -1:
            # No ### found, try numbered list markers
            for marker in ["1.", "1)"]:
                pos = text.find(marker)
                if pos != -1:
                    split_pos = pos
                    break
        
        if split_pos == -1:
            # No marker found, entire text is overview
            overview = text.strip()
            details = ""
        else:
            # Split into overview and details
            overview = text[:split_pos].strip()
            details = text[split_pos:].strip()
        
        if debug:
            print(f"[ExtractMethod] Input length: {len(method_text)}")
            print(f"[ExtractMethod] Overview ({len(overview)} chars): {overview[:100]}...")
            print(f"[ExtractMethod] Details ({len(details)} chars): {details[:100] if details else '[EMPTY]'}...")
        
        return overview, details
    
    def _check_cot_format_violation(self, cot_text: str) -> bool:
        """
        Check if CoT contains markdown headers indicating reward hacking.
        
        CoT should be pure reasoning without formatted sections like "## Method" or "### Step".
        
        Args:
            cot_text: The Chain-of-Thought text
            
        Returns:
            True if format violation detected, False otherwise
        """
        if not cot_text:
            return False
        
        # Check for markdown headers (## or ###)
        import re
        
        # Pattern matches ## or ### at the start of a line
        header_pattern = r'^#{2,}\s+'
        if re.search(header_pattern, cot_text, re.MULTILINE):
            return True
        
        # Also check for numbered list patterns like "1." or "1)" at start of lines
        # that look like structured Method content
        method_indicators = [
            r'^##\s+Method',
            r'^###\s+',
            r'^\*\*Step\s+\d+',
        ]
        
        for pattern in method_indicators:
            if re.search(pattern, cot_text, re.MULTILINE | re.IGNORECASE):
                return True
        
        return False
    
    def _compute_eaig_reward(
        self,
        base_log_p: torch.Tensor,
        cot_log_p: torch.Tensor,
        valid_mask: torch.Tensor,
        base_entropy: Optional[torch.Tensor] = None,  # True Shannon entropy
        sample_idx: int = 0,
    ) -> tuple:
        """
        Compute Uncertainty-Weighted Information Gain (EAIG).
        
        Only computes IG on high-uncertainty (difficult) tokens where base model is uncertain.
        Uses true Shannon entropy if available, otherwise falls back to NLL as proxy.
        
        Args:
            base_log_p: Base model log probs [batch, seq]
            cot_log_p: Policy model log probs [batch, seq]  
            valid_mask: Valid token mask [batch, seq]
            base_entropy: True Shannon entropy [batch, seq], optional
            sample_idx: Sample index for visualization
            
        Returns:
            Tuple of (eaig_reward [batch], info dict)
        """
        batch_size = base_log_p.shape[0]
        device = base_log_p.device
        
        # 1. Compute uncertainty measure
        # Prefer true entropy if available, otherwise use NLL as proxy
        if base_entropy is not None:
            uncertainty = base_entropy * valid_mask  # Use true Shannon entropy
            use_true_entropy = True
            print("[EAIG] Using true Shannon entropy for token selection")
        else:
            uncertainty = (-base_log_p) * valid_mask  # Use NLL as entropy proxy
            use_true_entropy = False
            print("[EAIG] Using NLL as entropy proxy for token selection")
        
        # 2. Dynamic threshold: top_p_ratio quantile per sample
        eaig_rewards = torch.zeros(batch_size, device=device)
        mask_counts = torch.zeros(batch_size, device=device)
        total_token_counts = torch.zeros(batch_size, device=device)
        
        for i in range(batch_size):
            valid_uncertainty = uncertainty[i][valid_mask[i] > 0]
            if len(valid_uncertainty) == 0:
                continue
            
            # Track total valid tokens
            total_token_counts[i] = len(valid_uncertainty)
            
            # Get threshold as top_p_ratio quantile
            threshold = torch.quantile(valid_uncertainty, 1 - self.eaig_top_p_ratio)
            
            # Create mask for high-uncertainty tokens
            mask = ((uncertainty[i] > threshold) & (valid_mask[i] > 0)).float()
            
            # Compute IG only on masked tokens (still using log probs for IG)
            ig = cot_log_p[i] - base_log_p[i]  # Positive = improvement
            masked_ig = ig * mask
            
            # Average over masked tokens
            mask_sum = mask.sum()
            if mask_sum > 0:
                eaig_rewards[i] = masked_ig.sum() / mask_sum
                mask_counts[i] = mask_sum
        
        # Info for logging
        info = {
            "eaig_mean": eaig_rewards.mean().item(),
            "eaig_std": eaig_rewards.std().item(),
            "mask_count_mean": mask_counts.mean().item(),
            "total_token_count_mean": total_token_counts.mean().item(),
            "use_true_entropy": use_true_entropy,
        }
        
        return eaig_rewards, info
    
    def _shape_eaig_reward(self, eaig: torch.Tensor) -> torch.Tensor:
        """
        Apply piecewise reward shaping to EAIG.
        
        Default Thresholds: [1.0, 1.5, 2.0] (based on observed EAIG distribution)
        Default Rewards:    [0.0, 0.5, 0.8, 1.0]
        
        - eaig < 1.0: reward = 0 (low information gain)
        - 1.0 <= eaig < 1.5: reward = 0.5
        - 1.5 <= eaig < 2.0: reward = 0.8
        - eaig >= 2.0: reward = 1.0
        
        Args:
            eaig: Raw EAIG values [batch]
            
        Returns:
            Shaped reward values [batch]
        """
        shaped = torch.zeros_like(eaig)
        
        thresholds = self.eaig_shape_thresholds  # default: [1.0, 1.5, 2.0]
        rewards = self.eaig_shape_rewards  # default: [0.0, 0.5, 0.8, 1.0]
        
        # Apply piecewise shaping
        # eaig < 0 → 0
        shaped = torch.where(eaig < thresholds[0], 
                            torch.tensor(rewards[0], device=eaig.device), shaped)
        # 0 <= eaig < 0.05 → 0.5
        shaped = torch.where((eaig >= thresholds[0]) & (eaig < thresholds[1]),
                            torch.tensor(rewards[1], device=eaig.device), shaped)
        # 0.05 <= eaig < 0.1 → 0.8
        shaped = torch.where((eaig >= thresholds[1]) & (eaig < thresholds[2]),
                            torch.tensor(rewards[2], device=eaig.device), shaped)
        # eaig >= 0.1 → 1.0
        shaped = torch.where(eaig >= thresholds[2],
                            torch.tensor(rewards[3], device=eaig.device), shaped)
        
        return shaped
    
    def _visualize_entropy_heatmap(
        self,
        text: str,
        token_nlls: list,
        tokens: list,
        save_path: str,
        title: str = "Token Entropy Heatmap",
        top_p_ratio: float = None,
    ):
        """
        Generate and save an entropy heatmap visualization (paper-style).
        
        Uses red-blue color scheme:
        - Red: High entropy (high uncertainty)
        - Blue: Low entropy (low uncertainty)  
        - Gray: Medium entropy
        
        Highlights tokens selected by EAIG threshold if top_p_ratio is provided.
        
        Args:
            text: Original text
            token_nlls: NLL/Entropy values for each token
            tokens: Token strings
            save_path: Path to save the image
            title: Plot title
            top_p_ratio: Top P% ratio for token selection
        """
        try:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            import os
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Get actual NLL/Entropy statistics
            nlls = np.array(token_nlls)
            nll_min, nll_max = nlls.min(), nlls.max()
            nll_mean = nlls.mean()
            
            # Compute selection threshold
            threshold_val = None
            if top_p_ratio is not None:
                threshold_val = np.quantile(nlls, 1 - top_p_ratio)
            
            # Normalize NLLs to [-1, 1] for bidirectional color mapping
            if nll_max > nll_min:
                # Map to [-1, 1]: low entropy -> -1 (blue), high entropy -> 1 (red)
                nlls_norm = 2 * (nlls - nll_min) / (nll_max - nll_min) - 1
            else:
                nlls_norm = np.zeros_like(nlls)
            
            def score_to_color(score: float):
                """Convert score (-1 to 1) to RGBA color"""
                if score > 0.1:  # High entropy -> Red
                    intensity = min(abs(score), 1.0)
                    return (1.0, 0.7 - intensity * 0.5, 0.7 - intensity * 0.5, 0.3 + intensity * 0.5)
                elif score < -0.1:  # Low entropy -> Blue
                    intensity = min(abs(score), 1.0)
                    return (0.7 - intensity * 0.4, 0.75 - intensity * 0.3, 1.0, 0.3 + intensity * 0.5)
                else:  # Medium -> Gray
                    return (0.95, 0.95, 0.95, 0.5)
            
            # Layout parameters - use line-based coordinate system
            char_width = 0.006
            margin_left = 0.02
            margin_right = 0.98
            line_width = margin_right - margin_left
            
            # First pass: calculate number of lines needed
            x = 0
            n_lines = 1
            for token in tokens:
                token_display = token.replace('▁', ' ').replace('Ġ', ' ').replace('\n', '↵')
                token_width = len(token_display) * char_width
                if x + token_width > line_width:
                    x = 0
                    n_lines += 1
                x += token_width
            
            # Calculate figure dimensions
            line_height_inches = 0.25
            header_height = 1.6  # Space for title + legend
            fig_height = max(4, min(80, n_lines * line_height_inches + header_height))
            
            # Create figure with proper coordinate system
            fig, ax = plt.subplots(figsize=(16, fig_height))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, n_lines + 3)  # +3 for header space
            ax.axis('off')
            
            # Draw title at top
            ax.text(0.02, n_lines + 2.5, title, fontsize=12, fontweight='bold', va='top')
            
            # Draw legend
            legend_y = n_lines + 1.8
            # Format: (x_pos, facecolor, edgecolor, label)
            legend_items = [
                (0.02, (0.4, 0.6, 1.0, 0.7), None, f"Low < {nll_min + (nll_max-nll_min)*0.3:.2f}"),
                (0.20, (0.95, 0.95, 0.95, 0.7), None, f"Mid ~ {nll_mean:.2f}"),
                (0.38, (1.0, 0.5, 0.5, 0.7), None, f"High > {nll_min + (nll_max-nll_min)*0.7:.2f}")
            ]
            
            if threshold_val is not None:
                legend_items.append(
                    (0.60, (1.0, 1.0, 1.0, 0.0), 'black', f"Selected (Top {top_p_ratio*100:.0f}% > {threshold_val:.2f})")
                )
            
            for x_pos, facecolor, edgecolor, label in legend_items:
                rect = patches.Rectangle((x_pos, legend_y - 0.3), 0.03, 0.4, 
                                         facecolor=facecolor, 
                                         edgecolor=edgecolor if edgecolor else 'none',
                                         linewidth=1.5 if edgecolor else 0)
                ax.add_patch(rect)
                ax.text(x_pos + 0.04, legend_y, label, fontsize=9, va='center')
            
            # Add entropy range info
            ax.text(0.88, legend_y, f"Range: [{nll_min:.2f}, {nll_max:.2f}]", 
                   fontsize=9, va='center', color='gray')
            
            # Draw tokens with colored backgrounds
            x = margin_left
            current_line = n_lines  # Start from top
            rect_height = 0.7
            font_size = 7
            
            for idx, (token, score) in enumerate(zip(tokens, nlls_norm)):
                token_display = token.replace('▁', ' ').replace('Ġ', ' ').replace('\n', '↵')
                token_width = len(token_display) * char_width
                
                # Wrap to next line if needed
                if x + token_width > margin_right:
                    x = margin_left
                    current_line -= 1
                
                # Draw background rectangle (no overlap)
                color = score_to_color(score)
                
                # Check selection status
                is_selected = False
                if threshold_val is not None and nlls[idx] > threshold_val:
                    is_selected = True
                
                rect = patches.Rectangle(
                    (x, current_line - rect_height/2),
                    token_width,
                    rect_height,
                    facecolor=color,
                    edgecolor='black' if is_selected else 'none',
                    linewidth=1.5 if is_selected else 0
                )
                ax.add_patch(rect)
                
                # Draw token text
                font_weight = 'bold' if is_selected else 'normal'
                ax.text(x + token_width/2, current_line, token_display, 
                       fontsize=font_size, fontfamily='DejaVu Sans Mono', 
                       fontweight=font_weight,
                       ha='center', va='center', color='black')
                
                x += token_width
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"[EAIG] Saved entropy heatmap: {save_path} (n_lines={n_lines}, n_tokens={len(tokens)})")
            if threshold_val is not None:
                print(f"[EAIG] Top {top_p_ratio*100:.0f}% threshold: {threshold_val:.4f}")
            print(f"[EAIG] NLL stats: min={nll_min:.3f}, max={nll_max:.3f}, mean={nll_mean:.3f}")
            
        except Exception as e:
            import traceback
            print(f"[EAIG] Failed to save heatmap: {e}")
            traceback.print_exc()
    
    def _shape_semantic_reward(self, r_gain: torch.Tensor) -> torch.Tensor:
        """
        Apply piecewise reward shaping to semantic gain.
        
        Thresholds: [0.01, 0.05, 0.1]
        Rewards:    [0.0,  0.5,  0.8, 1.0]
        
        - r_gain < 0.01: reward = 0
        - 0.01 <= r_gain < 0.05: reward = 0.5
        - 0.05 <= r_gain < 0.1: reward = 0.8
        - r_gain >= 0.1: reward = 1.0
        
        Args:
            r_gain: Raw semantic gain values [batch]
            
        Returns:
            Shaped reward values [batch]
        """
        shaped = torch.zeros_like(r_gain)
        
        thresholds = self.semantic_shape_thresholds  # [0.01, 0.05, 0.1]
        rewards = self.semantic_shape_rewards  # [0.0, 0.5, 0.8, 1.0]
        
        # Apply piecewise shaping
        shaped = torch.where(r_gain < thresholds[0], 
                            torch.tensor(rewards[0], device=r_gain.device), shaped)
        shaped = torch.where((r_gain >= thresholds[0]) & (r_gain < thresholds[1]),
                            torch.tensor(rewards[1], device=r_gain.device), shaped)
        shaped = torch.where((r_gain >= thresholds[1]) & (r_gain < thresholds[2]),
                            torch.tensor(rewards[2], device=r_gain.device), shaped)
        shaped = torch.where(r_gain >= thresholds[2],
                            torch.tensor(rewards[3], device=r_gain.device), shaped)
        
        return shaped
    
    def _compute_pairwise_similarity(self, texts_a: list, texts_b: list) -> np.ndarray:
        """
        Compute pairwise cosine similarity between two lists of texts.
        
        Args:
            texts_a: First list of texts
            texts_b: Second list of texts (same length as texts_a)
            
        Returns:
            numpy array of cosine similarities in [-1, 1]
        """
        if not texts_a or not texts_b or len(texts_a) != len(texts_b):
            return np.zeros(len(texts_a) if texts_a else 0)
        
        # Check for empty inputs and print debug info
        empty_indices_a = [i for i, t in enumerate(texts_a) if not t or not t.strip()]
        empty_indices_b = [i for i, t in enumerate(texts_b) if not t or not t.strip()]
        
        if empty_indices_a or empty_indices_b:
            print(f"[SemanticSim] ⚠️ Empty inputs detected!")
            if empty_indices_a:
                print(f"[SemanticSim]   texts_a empty at indices: {empty_indices_a}")
                for idx in empty_indices_a[:3]:  # Print first 3
                    print(f"[SemanticSim]   texts_a[{idx}] = '{texts_a[idx] if texts_a[idx] else '[EMPTY]'}'")
            if empty_indices_b:
                print(f"[SemanticSim]   texts_b empty at indices: {empty_indices_b}")
                for idx in empty_indices_b[:3]:  # Print first 3
                    print(f"[SemanticSim]   texts_b[{idx}] = '{texts_b[idx] if texts_b[idx] else '[EMPTY]'}'")
        
        # Get embeddings
        emb_a = self._get_embeddings_from_api(texts_a)
        emb_b = self._get_embeddings_from_api(texts_b)
        
        if emb_a is None or emb_b is None:
            return np.zeros(len(texts_a))
        
        # Normalize and compute cosine similarity
        emb_a_norm = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
        emb_b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
        
        cos_sim = (emb_a_norm * emb_b_norm).sum(axis=1)
        return cos_sim
    
    def _compute_contrastive_semantic_gain(
        self,
        gen_overviews: list,
        gt_overviews: list,
        prompts: list,
    ) -> tuple:
        """
        Compute contrastive semantic gain reward.
        
        Formula:
            S_base = Sim(Prompt, GT_Overview)
            S_model = Sim(Gen_Overview, GT_Overview)
            R_gain = ReLU(S_model - S_base)
        
        Args:
            gen_overviews: Generated Method overviews
            gt_overviews: Ground truth Method overviews
            prompts: Input prompts (Context + Motivation)
            
        Returns:
            Tuple of (r_gain tensor, info dict)
        """
        batch_size = len(gen_overviews)
        r_gain = torch.zeros(batch_size)
        
        info = {
            "s_base_mean": 0.0,
            "s_model_mean": 0.0,
            "r_gain_mean": 0.0,
        }
        
        try:
            # Filter valid samples
            valid_indices = []
            valid_gen_overviews = []
            valid_gt_overviews = []
            valid_prompts = []
            
            for i in range(batch_size):
                gen_ov = gen_overviews[i].strip() if gen_overviews[i] else ""
                gt_ov = gt_overviews[i].strip() if gt_overviews[i] else ""
                prompt = prompts[i].strip() if prompts[i] else ""
                
                if gen_ov and gt_ov and prompt:
                    valid_indices.append(i)
                    valid_gen_overviews.append(gen_ov)
                    valid_gt_overviews.append(gt_ov)
                    valid_prompts.append(prompt)
            
            if not valid_indices:
                print("[SemanticSim] ⚠️ No valid samples for contrastive gain")
                return r_gain, info
            
            # Compute S_base: Sim(Prompt, GT_Overview)
            s_base = self._compute_pairwise_similarity(valid_prompts, valid_gt_overviews)
            
            # Compute S_model: Sim(Gen_Overview, GT_Overview)
            s_model = self._compute_pairwise_similarity(valid_gen_overviews, valid_gt_overviews)
            
            # Compute R_gain: ReLU(S_model - S_base)
            if self.use_contrastive_gain:
                gain = np.maximum(0, s_model - s_base)  # ReLU
            else:
                # Just use normalized S_model without subtracting baseline
                gain = (s_model + 1) / 2  # Map [-1,1] to [0,1]
            
            # Fill results
            for j, idx in enumerate(valid_indices):
                r_gain[idx] = gain[j]
            
            # Update info
            info["s_base_mean"] = float(s_base.mean())
            info["s_model_mean"] = float(s_model.mean())
            info["r_gain_mean"] = float(gain.mean())
            
            print(f"[SemanticSim] S_base: mean={s_base.mean():.4f}, S_model: mean={s_model.mean():.4f}")
            print(f"[SemanticSim] R_gain (contrastive): mean={gain.mean():.4f}, std={gain.std():.4f}")
            
        except Exception as e:
            print(f"[SemanticSim] Error computing contrastive gain: {e}")
            import traceback
            traceback.print_exc()
        
        return r_gain, info
    
    def _convert_to_python_list(self, obj):
        """
        Convert numpy arrays and nested structures to Python lists.
        
        This is needed because data loaded from parquet may contain numpy arrays
        instead of Python lists.
        """
        if obj is None:
            return None
        if isinstance(obj, np.ndarray):
            return [self._convert_to_python_list(item) for item in obj.tolist()]
        if isinstance(obj, list):
            return [self._convert_to_python_list(item) for item in obj]
        if isinstance(obj, dict):
            return {k: self._convert_to_python_list(v) for k, v in obj.items()}
        return obj
    
    def _prepare_fwd_batch(self, batch: DataProto) -> Tuple[Optional[DataProto], Optional[torch.Tensor]]:
        """
        Prepare a batch for computing R_fwd = log P(I_GT | M, Z).
        
        We construct sequences: [Context + Motivation + CoT_pred + Method_GT]
        and compute log probs only for the Method_GT tokens.
        
        The key insight: we reuse the SAME batch structure but replace responses
        with Method_GT tokens. This maintains FSDP compatibility.
        
        Args:
            batch: Original batch with responses (CoT_pred)
            
        Returns:
            Tuple of (fwd_batch, method_gt_mask) where:
            - fwd_batch: DataProto with Method_GT as responses
            - method_gt_mask: [batch_size, response_length] mask for valid Method_GT tokens
        """
        try:
            batch_size = len(batch)
            
            # Get original tensors
            original_input_ids = batch.batch["input_ids"]
            original_attention_mask = batch.batch["attention_mask"]
            original_position_ids = batch.batch["position_ids"]
            original_responses = batch.batch["responses"]
            original_prompts = batch.batch["prompts"]
            
            prompt_length = original_prompts.shape[-1]
            response_length = original_responses.shape[-1]
            total_length = original_input_ids.shape[-1]
            device = original_input_ids.device
            
            # We'll construct new sequences: [original_prompt + CoT_pred + Method_GT]
            # But to maintain batch shape compatibility, we need to:
            # 1. Use original prompt (Context + Motivation)
            # 2. Concatenate CoT_pred + Method_GT as the new "response"
            # 3. Truncate/pad to fit in response_length
            
            new_input_ids = original_input_ids.clone()
            new_attention_mask = original_attention_mask.clone()
            new_position_ids = original_position_ids.clone()
            new_responses = torch.full_like(original_responses, self.tokenizer.pad_token_id or 0)
            method_gt_mask = torch.zeros((batch_size, response_length), dtype=torch.long, device=device)
            
            valid_samples = 0
            
            for i in range(batch_size):
                # Get CoT from response
                # The response = CoT_pred, which ends with method prediction
                # We need to parse out just the CoT part (thinking process)
                valid_response_mask = original_attention_mask[i, prompt_length:]
                valid_response_length = int(valid_response_mask.sum().item())
                valid_response_ids = original_responses[i, :valid_response_length]
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                
                # Parse to get CoT (thinking) part
                cot_text, _ = parse_model_output(response_str)
                
                # Get ground truth method
                reward_model_data = batch.non_tensor_batch.get("reward_model", [{}] * batch_size)
                if i < len(reward_model_data):
                    rm_data = reward_model_data[i]
                    if isinstance(rm_data, np.ndarray):
                        rm_data = rm_data.item() if rm_data.size == 1 else {}
                else:
                    rm_data = {}
                
                ground_truth = rm_data.get("ground_truth", {})
                if isinstance(ground_truth, np.ndarray):
                    ground_truth = ground_truth.item() if ground_truth.size == 1 else {}
                
                method_gt = ground_truth.get("method_gt", "")
                
                # If use_overview_only, extract only the Overview from method_gt
                if self.use_overview_only and method_gt:
                    method_gt, _ = self._extract_method_parts(method_gt)
                
                if not method_gt or not cot_text:
                    # Skip samples without valid data
                    valid_samples += 1
                    continue
                
                # Tokenize CoT + Method_GT as new response
                # Format: CoT tokens + Method_GT tokens
                try:
                    cot_ids = self.tokenizer.encode(cot_text, add_special_tokens=False, return_tensors="pt")[0]
                    method_gt_ids = self.tokenizer.encode(method_gt, add_special_tokens=False, return_tensors="pt")[0]
                except Exception:
                    valid_samples += 1
                    continue
                
                # Concatenate CoT + Method_GT
                combined_ids = torch.cat([cot_ids, method_gt_ids])
                cot_len = len(cot_ids)
                method_gt_len = len(method_gt_ids)
                combined_len = len(combined_ids)
                
                if combined_len > response_length:
                    # Truncate: keep as much CoT as possible, but prioritize Method_GT
                    if method_gt_len >= response_length:
                        # Method_GT alone is too long, truncate it
                        combined_ids = method_gt_ids[:response_length]
                        cot_len = 0
                        method_gt_len = response_length
                    else:
                        # Truncate CoT to fit
                        available_for_cot = response_length - method_gt_len
                        cot_ids = cot_ids[-available_for_cot:]  # Keep end of CoT
                        combined_ids = torch.cat([cot_ids, method_gt_ids])
                        cot_len = len(cot_ids)
                    combined_len = len(combined_ids)
                
                # Create new response with left-padding
                pad_len = response_length - combined_len
                if pad_len > 0:
                    padded_response = torch.cat([
                        torch.full((pad_len,), self.tokenizer.pad_token_id or 0, dtype=torch.long),
                        combined_ids
                    ])
                    response_mask = torch.cat([
                        torch.zeros(pad_len, dtype=torch.long),
                        torch.ones(combined_len, dtype=torch.long)
                    ])
                    # Method_GT mask: only the Method_GT part at the end
                    method_mask = torch.cat([
                        torch.zeros(pad_len + cot_len, dtype=torch.long),
                        torch.ones(method_gt_len, dtype=torch.long)
                    ])
                else:
                    padded_response = combined_ids
                    response_mask = torch.ones(response_length, dtype=torch.long)
                    method_mask = torch.cat([
                        torch.zeros(cot_len, dtype=torch.long),
                        torch.ones(method_gt_len, dtype=torch.long)
                    ])
                
                # Update tensors
                new_responses[i] = padded_response.to(device)
                
                # Reconstruct input_ids: prompt + new_response
                new_input_ids[i, prompt_length:] = padded_response.to(device)
                
                # Update attention mask for response part
                new_attention_mask[i, prompt_length:] = response_mask.to(device)
                
                # Recompute position_ids
                full_mask = new_attention_mask[i]
                new_pos = (full_mask.cumsum(dim=-1) - 1).clamp(min=0)
                new_position_ids[i] = new_pos
                
                # Store method_gt mask
                method_gt_mask[i] = method_mask.to(device)
                
                valid_samples += 1
            
            if valid_samples == 0:
                print("[IdeaGen] Warning: No valid samples for fwd batch")
                return None, None
            
            # Verify batch validity
            min_valid_tokens = new_attention_mask.sum(dim=-1).min().item()
            if min_valid_tokens == 0:
                print("[IdeaGen] Warning: Some samples have 0 valid tokens in fwd batch")
                return None, None
            
            # Create new DataProto
            new_batch_dict = {
                "input_ids": new_input_ids,
                "attention_mask": new_attention_mask,
                "position_ids": new_position_ids,
                "responses": new_responses,
                "prompts": original_prompts.clone(),
            }
            
            new_tensor_dict = TensorDict(new_batch_dict, batch_size=[batch_size])
            
            meta_info = batch.meta_info.copy()
            
            fwd_batch = DataProto(
                batch=new_tensor_dict,
                non_tensor_batch={},
                meta_info=meta_info,
            )
            
            return fwd_batch, method_gt_mask
            
        except Exception as e:
            print(f"[IdeaGen] Error preparing fwd batch: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def _prepare_base_fwd_batch(self, batch: DataProto) -> Tuple[Optional[DataProto], Optional[torch.Tensor]]:
        """
        Prepare a batch for computing BaseLogP = log P(I_GT | Prompt) without CoT.
        
        This constructs sequences: [Prompt + Method_GT] (no CoT)
        to measure the baseline probability of generating Method_GT given only the prompt.
        
        The information gain is then: IG = CoTLogP - BaseLogP
        which measures how much the CoT helps in generating the ground truth method.
        
        Args:
            batch: Original batch with responses
            
        Returns:
            Tuple of (base_fwd_batch, method_gt_mask) where:
            - base_fwd_batch: DataProto with Method_GT as responses (no CoT)
            - method_gt_mask: [batch_size, response_length] mask for valid Method_GT tokens
        """
        try:
            batch_size = len(batch)
            
            # Get original tensors
            original_input_ids = batch.batch["input_ids"]
            original_attention_mask = batch.batch["attention_mask"]
            original_position_ids = batch.batch["position_ids"]
            original_responses = batch.batch["responses"]
            original_prompts = batch.batch["prompts"]
            
            prompt_length = original_prompts.shape[-1]
            response_length = original_responses.shape[-1]
            total_length = original_input_ids.shape[-1]
            device = original_input_ids.device
            
            # Initialize new tensors
            new_input_ids = original_input_ids.clone()
            new_attention_mask = original_attention_mask.clone()
            new_position_ids = original_position_ids.clone()
            new_responses = torch.full_like(original_responses, self.tokenizer.pad_token_id or 0)
            method_gt_mask = torch.zeros((batch_size, response_length), dtype=torch.long, device=device)
            
            valid_samples = 0
            
            for i in range(batch_size):
                # Get ground truth method
                reward_model_data = batch.non_tensor_batch.get("reward_model", [{}] * batch_size)
                if i < len(reward_model_data):
                    rm_data = reward_model_data[i]
                    if isinstance(rm_data, np.ndarray):
                        rm_data = rm_data.item() if rm_data.size == 1 else {}
                else:
                    rm_data = {}
                
                ground_truth = rm_data.get("ground_truth", {})
                if isinstance(ground_truth, np.ndarray):
                    ground_truth = ground_truth.item() if ground_truth.size == 1 else {}
                
                method_gt = ground_truth.get("method_gt", "")
                
                # NOTE: For EAIG, we use the FULL Method (not just Overview)
                # The Overview extraction (use_overview_only) only applies to semantic reward
                # EAIG should evaluate on all tokens to capture uncertainty across the entire Method
                
                if not method_gt:
                    # Skip samples without valid data
                    valid_samples += 1
                    continue
                
                # Tokenize Method_GT only (no CoT)
                try:
                    method_gt_ids = self.tokenizer.encode(method_gt, add_special_tokens=False, return_tensors="pt")[0]
                except Exception:
                    valid_samples += 1
                    continue
                
                method_gt_len = len(method_gt_ids)
                
                if method_gt_len == 0:
                    valid_samples += 1
                    continue
                
                # Truncate if needed
                if method_gt_len > response_length:
                    method_gt_ids = method_gt_ids[:response_length]
                    method_gt_len = response_length
                
                # Create new response with left-padding (Method_GT only, no CoT)
                pad_len = response_length - method_gt_len
                if pad_len > 0:
                    padded_response = torch.cat([
                        torch.full((pad_len,), self.tokenizer.pad_token_id or 0, dtype=torch.long),
                        method_gt_ids
                    ])
                    response_mask = torch.cat([
                        torch.zeros(pad_len, dtype=torch.long),
                        torch.ones(method_gt_len, dtype=torch.long)
                    ])
                    # All non-padding tokens are Method_GT tokens
                    method_mask = response_mask.clone()
                else:
                    padded_response = method_gt_ids
                    response_mask = torch.ones(response_length, dtype=torch.long)
                    method_mask = torch.ones(response_length, dtype=torch.long)
                
                # Update tensors
                new_responses[i] = padded_response.to(device)
                
                # Reconstruct input_ids: prompt + new_response (Method_GT only)
                new_input_ids[i, prompt_length:] = padded_response.to(device)
                
                # Update attention mask for response part
                new_attention_mask[i, prompt_length:] = response_mask.to(device)
                
                # Recompute position_ids
                full_mask = new_attention_mask[i]
                new_pos = (full_mask.cumsum(dim=-1) - 1).clamp(min=0)
                new_position_ids[i] = new_pos
                
                # Store method_gt mask
                method_gt_mask[i] = method_mask.to(device)
                
                valid_samples += 1
            
            if valid_samples == 0:
                print("[IdeaGen] Warning: No valid samples for base_fwd batch")
                return None, None
            
            # Verify batch validity
            min_valid_tokens = new_attention_mask.sum(dim=-1).min().item()
            if min_valid_tokens == 0:
                print("[IdeaGen] Warning: Some samples have 0 valid tokens in base_fwd batch")
                return None, None
            
            # Create new DataProto
            new_batch_dict = {
                "input_ids": new_input_ids,
                "attention_mask": new_attention_mask,
                "position_ids": new_position_ids,
                "responses": new_responses,
                "prompts": original_prompts.clone(),
            }
            
            new_tensor_dict = TensorDict(new_batch_dict, batch_size=[batch_size])
            
            meta_info = batch.meta_info.copy()
            
            base_fwd_batch = DataProto(
                batch=new_tensor_dict,
                non_tensor_batch={},
                meta_info=meta_info,
            )
            
            return base_fwd_batch, method_gt_mask
            
        except Exception as e:
            print(f"[IdeaGen] Error preparing base_fwd batch: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    def _compute_sequence_log_prob(
        self, 
        token_log_probs: torch.Tensor, 
        response_mask: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute sequence-level log probability from token-level log probs.
        
        Args:
            token_log_probs: [batch_size, seq_len] token-level log probs
            response_mask: [batch_size, seq_len] mask for valid tokens
            normalize: Whether to normalize by sequence length
            
        Returns:
            [batch_size] sequence-level log probs
        """
        # Mask and sum
        masked_log_probs = token_log_probs * response_mask.float()
        seq_log_probs = masked_log_probs.sum(dim=-1)
        
        if normalize:
            seq_lengths = response_mask.sum(dim=-1).clamp(min=1)
            seq_log_probs = seq_log_probs / seq_lengths
        
        return seq_log_probs
    
    def _compute_entropy_rewards(
        self,
        batch: DataProto,
        old_log_probs: torch.Tensor,
        fwd_log_probs: Optional[torch.Tensor] = None,
        fwd_target_mask: Optional[torch.Tensor] = None,
        base_fwd_log_probs: Optional[torch.Tensor] = None,
        base_fwd_target_mask: Optional[torch.Tensor] = None,
        base_fwd_entropys: Optional[torch.Tensor] = None,  # True Shannon entropy for EAIG token selection
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute the full entropy-based rewards with information gain.
        
        The key design:
        - BaseLogP = (1/L) Σ log P(y_t^GT | Prompt)
        - CoTLogP = (1/L) Σ log P(y_t^GT | Prompt + CoT)
        - Information Gain (IG) = CoTLogP - BaseLogP
        - If IG ≤ 0: reward = 0 (CoT doesn't help or hurts)
        - If IG > 0: reward = 1 - exp(-k * IG) ∈ (0, 1]
        
        CRITICAL FIX for Reward Hacking:
        When CoTLogP cannot be computed (mask all zeros due to truncation/parse failure),
        we should NOT compute IG = 0 - BaseLogP (which gives positive values!).
        Instead, we give a fixed penalty to discourage truncation/format errors.
        
        Args:
            batch: DataProto with responses
            old_log_probs: [batch_size, response_len] log P(Z|M)
            fwd_log_probs: [batch_size, response_len] log P(I_GT|M,Z) - CoTLogP
            fwd_target_mask: [batch_size, response_len] mask for CoTLogP
            base_fwd_log_probs: [batch_size, response_len] log P(I_GT|M) - BaseLogP
            base_fwd_target_mask: [batch_size, response_len] mask for BaseLogP
            
        Returns:
            Tuple of (reward_tensor, reward_extra_info)
        """
        batch_size = len(batch)
        response_mask = batch.batch.get("response_mask", compute_response_mask(batch))
        response_length = response_mask.shape[-1]
        
        # Initialize reward components
        r_fwd = torch.zeros(batch_size)
        r_sem = torch.zeros(batch_size)
        
        # For logging
        information_gain = torch.zeros(batch_size)
        
        # Track which samples have valid CoT for logging
        valid_cot_mask = torch.ones(batch_size, dtype=torch.bool)
        
        # ===== Compute R_fwd using Information Gain =====
        # R_fwd = IG = CoTLogP - BaseLogP (raw, without shaping)
        # This is used for comparison with EAIG
        
        if (fwd_log_probs is not None and fwd_target_mask is not None and
            base_fwd_log_probs is not None and base_fwd_target_mask is not None):
            
            # Check which samples have valid masks (non-zero sum)
            fwd_mask_valid = fwd_target_mask.sum(dim=-1) > 0  # [batch_size]
            base_mask_valid = base_fwd_target_mask.sum(dim=-1) > 0  # [batch_size]
            both_valid = fwd_mask_valid & base_mask_valid
            valid_cot_mask = both_valid
            
            n_valid = both_valid.sum().item()
            n_invalid = batch_size - n_valid
            
            if n_invalid > 0:
                print(f"[IdeaGen] WARNING: {n_invalid}/{batch_size} samples have invalid CoT")
            
            # Compute CoTLogP: log P(I_GT | Prompt + CoT)
            cot_log_p = self._compute_sequence_log_prob(fwd_log_probs, fwd_target_mask, normalize=True)
            
            # Compute BaseLogP: log P(I_GT | Prompt) without CoT
            base_log_p = self._compute_sequence_log_prob(base_fwd_log_probs, base_fwd_target_mask, normalize=True)
            
            # Compute Information Gain for valid samples only
            information_gain[both_valid] = cot_log_p[both_valid] - base_log_p[both_valid]
            
            # R_fwd = raw Information Gain (for comparison with EAIG)
            r_fwd = information_gain.clone()
            
            print(f"[IdeaGen] Information Gain: mean={information_gain[both_valid].mean().item() if n_valid > 0 else 0:.4f}")
            print(f"[IdeaGen] Valid CoT ratio: {n_valid}/{batch_size}")
            
        elif fwd_log_probs is not None and fwd_target_mask is not None:
            # Only CoTLogP available, no BaseLogP
            fwd_mask_valid = fwd_target_mask.sum(dim=-1) > 0
            valid_cot_mask = fwd_mask_valid
            
            cot_log_p = self._compute_sequence_log_prob(fwd_log_probs, fwd_target_mask, normalize=True)
            r_fwd = cot_log_p.clone()  # Use raw log prob
            r_fwd[~fwd_mask_valid] = 0.0
            print(f"[IdeaGen] R_fwd (fallback): mean={r_fwd.mean().item():.4f}")
        else:
            # No log probs available
            print(f"[IdeaGen] R_fwd: using zeros (no log probs)")
        
        # ===== R_sem: Semantic Similarity Reward (Contrastive Gain) =====
        # Uses embedding API to compute contrastive semantic gain between generated and GT methods
        if self.use_semantic_similarity:
            # Verify embedding API is accessible (only on first call)
            self._load_embedding_model()
            
            if self.use_semantic_similarity:  # May be set to False if API is not accessible
                # Extract texts for semantic similarity
                pred_methods = []
                gt_methods = []
                prompt_texts = []
                
                prompts = batch.batch["prompts"]
                responses = batch.batch["responses"]
                attention_mask = batch.batch["attention_mask"]
                prompt_length = prompts.shape[-1]
                
                for i in range(batch_size):
                    # Get response
                    valid_response_mask = attention_mask[i, prompt_length:]
                    valid_response_length = int(valid_response_mask.sum().item())
                    valid_response_ids = responses[i, :valid_response_length]
                    response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                    
                    # Parse method from response
                    _, method_pred = parse_model_output(response_str)
                    pred_methods.append(method_pred if method_pred else "")
                    
                    # Get prompt text
                    prompt_ids = prompts[i]
                    prompt_str = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
                    prompt_texts.append(prompt_str)
                    
                    # Get ground truth method
                    reward_model_data = batch.non_tensor_batch.get("reward_model", [{}] * batch_size)
                    if i < len(reward_model_data):
                        rm_data = reward_model_data[i]
                        if isinstance(rm_data, np.ndarray):
                            rm_data = rm_data.item() if rm_data.size == 1 else {}
                    else:
                        rm_data = {}
                    
                    ground_truth = rm_data.get("ground_truth", {})
                    if isinstance(ground_truth, np.ndarray):
                        ground_truth = ground_truth.item() if ground_truth.size == 1 else {}
                    
                    method_gt = ground_truth.get("method_gt", "")
                    gt_methods.append(method_gt if method_gt else "")
                
                # Compute semantic similarity based on configuration
                if self.use_overview_only:
                    # Extract Overview from methods
                    gen_overviews = []
                    gt_overviews = []
                    
                    for i, method in enumerate(pred_methods):
                        # Debug first sample
                        overview, _ = self._extract_method_parts(method, debug=(i == 0))
                        gen_overviews.append(overview)
                    
                    for i, method in enumerate(gt_methods):
                        overview, _ = self._extract_method_parts(method, debug=(i == 0))
                        gt_overviews.append(overview)
                    
                    # Compute contrastive semantic gain
                    r_sem, sem_info = self._compute_contrastive_semantic_gain(
                        gen_overviews=gen_overviews,
                        gt_overviews=gt_overviews,
                        prompts=prompt_texts,
                    )
                    print(f"[IdeaGen] R_sem (contrastive gain): mean={r_sem.mean().item():.4f}, std={r_sem.std().item():.4f}")
                else:
                    # Use full method text (original behavior)
                    r_sem = self._compute_semantic_similarity(pred_methods, gt_methods)
                    print(f"[IdeaGen] R_sem (semantic): mean={r_sem.mean().item():.4f}, std={r_sem.std().item():.4f}")
        
        # ===== Compute response lengths for length normalization =====
        response_lengths = response_mask.sum(dim=-1)  # [batch_size]
        
        # ===== Format Check (Indicator Function) =====
        # Check CoT format - only samples with valid format receive rewards
        format_mask = torch.ones(batch_size)  # 1 = pass, 0 = violation
        format_violations = 0
        
        if self.use_format_penalty:
            prompts = batch.batch["prompts"]
            responses = batch.batch["responses"]
            attention_mask = batch.batch["attention_mask"]
            prompt_length = prompts.shape[-1]
            
            # Track different types of violations
            empty_cot_violations = 0
            short_cot_violations = 0
            markdown_violations = 0
            
            # 🔑 CoT length thresholds to prevent reward hacking
            # Model was generating short CoT to get high rewards - need stricter thresholds
            min_cot_length_hard = 1000  # Hard minimum: below this → zero reward
            min_cot_length_soft = 2500  # Soft minimum: below this → partial penalty (0.5-1.0)
            soft_penalty_samples = 0
            
            # Track CoT lengths for statistics
            cot_lengths = []
            penalty_factors = []
            
            for i in range(batch_size):
                # Get response text
                valid_response_mask = attention_mask[i, prompt_length:]
                valid_response_length = int(valid_response_mask.sum().item())
                valid_response_ids = responses[i, :valid_response_length]
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                
                # Parse CoT from response
                cot_text, _ = parse_model_output(response_str)
                
                # 🔑 CHECK 1: Empty CoT detection (critical for preventing reward hacking)
                if not cot_text or len(cot_text.strip()) == 0:
                    format_mask[i] = 0.0
                    format_violations += 1
                    empty_cot_violations += 1
                    # Also mark this sample as invalid in valid_cot_mask
                    valid_cot_mask[i] = False
                    cot_lengths.append(0)
                    penalty_factors.append(0.0)
                    continue
                
                cot_length = len(cot_text.strip())
                cot_lengths.append(cot_length)
                
                # 🔑 CHECK 2: CoT too short - HARD threshold (<1000 chars → zero reward)
                if cot_length < min_cot_length_hard:
                    format_mask[i] = 0.0
                    format_violations += 1
                    short_cot_violations += 1
                    valid_cot_mask[i] = False
                    penalty_factors.append(0.0)
                    continue
                
                # 🔑 CHECK 3: CoT moderately short - SOFT penalty (1000-3000 chars)
                # Apply a scaling factor between 0.5 and 1.0 based on length
                if cot_length < min_cot_length_soft:
                    # Linear interpolation: 1000 chars → 0.5, 3000 chars → 1.0
                    length_ratio = (cot_length - min_cot_length_hard) / (min_cot_length_soft - min_cot_length_hard)
                    length_penalty = 0.5 + 0.5 * length_ratio  # Range: [0.5, 1.0]
                    format_mask[i] = length_penalty
                    soft_penalty_samples += 1
                    penalty_factors.append(length_penalty)
                else:
                    penalty_factors.append(1.0)
                
                # CHECK 4: Markdown header violation (existing check)
                if self._check_cot_format_violation(cot_text):
                    format_mask[i] = 0.0
                    format_violations += 1
                    markdown_violations += 1
                    penalty_factors[-1] = 0.0  # Override the penalty factor
            
            # Print CoT length statistics
            if cot_lengths:
                cot_lengths_np = np.array(cot_lengths)
                penalty_factors_np = np.array(penalty_factors)
                print(f"[CoTLength] Stats: mean={cot_lengths_np.mean():.0f}, min={cot_lengths_np.min():.0f}, max={cot_lengths_np.max():.0f} chars")
                print(f"[CoTLength] Penalty factors: mean={penalty_factors_np.mean():.3f}, no_penalty={np.sum(penalty_factors_np == 1.0)}, partial={np.sum((penalty_factors_np > 0) & (penalty_factors_np < 1))}, zero={np.sum(penalty_factors_np == 0)}")
                
                # ===== CoT Length Anchoring (Auto-initialization) =====
                # Initialize target_cot_length from first batch if not set
                if self.use_length_anchor and not self._length_anchor_initialized:
                    # Use mean of non-zero CoT lengths from first batch as anchor
                    valid_lengths = cot_lengths_np[cot_lengths_np > 0]
                    if len(valid_lengths) > 0:
                        if self.target_cot_length is None:
                            self.target_cot_length = float(valid_lengths.mean())
                        self._length_anchor_initialized = True
                        print(f"[LengthAnchor] Initialized: target_cot_length={self.target_cot_length:.0f} chars, lambda={self.length_anchor_lambda}")
                
                # Apply length anchoring to format_mask (additional penalty for shortfall)
                if self.use_length_anchor and self._length_anchor_initialized and self.target_cot_length is not None:
                    length_anchor_factors = []
                    for i, cot_len in enumerate(cot_lengths):
                        if cot_len <= 0 or format_mask[i].item() == 0:
                            # Already penalized or empty
                            length_anchor_factors.append(format_mask[i].item())
                        elif cot_len < self.target_cot_length:
                            # Shortfall penalty: linear from lambda*1 at len=0 to 0 at len=target
                            shortfall_ratio = (self.target_cot_length - cot_len) / self.target_cot_length
                            anchor_penalty = 1.0 - self.length_anchor_lambda * shortfall_ratio
                            anchor_penalty = max(0.0, min(1.0, anchor_penalty))
                            # Combine with existing format_mask (multiply)
                            format_mask[i] = format_mask[i] * anchor_penalty
                            length_anchor_factors.append(anchor_penalty)
                        else:
                            # At or above target, no additional penalty
                            length_anchor_factors.append(1.0)
                    
                    # Log anchor statistics
                    anchor_factors_np = np.array(length_anchor_factors)
                    print(f"[LengthAnchor] Applied: mean_factor={anchor_factors_np.mean():.3f}, below_target={np.sum(cot_lengths_np < self.target_cot_length)}/{len(cot_lengths_np)}")
            
            if format_violations > 0 or soft_penalty_samples > 0:
                print(f"[FormatCheck] Total violations: {format_violations}/{batch_size}")
                if empty_cot_violations > 0:
                    print(f"[FormatCheck]   - Empty CoT: {empty_cot_violations}")
                if short_cot_violations > 0:
                    print(f"[FormatCheck]   - Short CoT (<{min_cot_length_hard} chars): {short_cot_violations}")
                if soft_penalty_samples > 0:
                    print(f"[FormatCheck]   - Moderate CoT ({min_cot_length_hard}-{min_cot_length_soft} chars, partial penalty): {soft_penalty_samples}")
                if markdown_violations > 0:
                    print(f"[FormatCheck]   - Markdown headers in CoT: {markdown_violations}")
        
        # ===== EAIG: Entropy-Aware Information Gain =====
        # Compute reward only on high-entropy (difficult) tokens
        r_eaig = torch.zeros(batch_size)
        eaig_info = {}
        
        if self.use_eaig:
            # Use the original token-level log probs (passed as arguments to this method)
            # base_fwd_log_probs: [batch, seq] - token-level log P(y|Prompt)
            # fwd_log_probs: [batch, seq] - token-level log P(y|Prompt+CoT)
            # base_fwd_target_mask: [batch, seq] - mask for GT Method tokens
            
            if base_fwd_log_probs is not None and fwd_log_probs is not None and base_fwd_target_mask is not None:
                # Use the GT Method mask for EAIG computation
                valid_mask = base_fwd_target_mask.float()
                
                r_eaig, eaig_info = self._compute_eaig_reward(
                    base_log_p=base_fwd_log_probs,
                    cot_log_p=fwd_log_probs,
                    valid_mask=valid_mask,
                    base_entropy=base_fwd_entropys,  # Pass true entropy if available
                )
                
                # 🔑 CRITICAL FIX: Zero out EAIG for samples with invalid CoT
                # This prevents reward hacking where model skips CoT generation
                # to directly output Method content and get high EAIG
                if valid_cot_mask is not None:
                    n_invalid_eaig = (~valid_cot_mask).sum().item()
                    if n_invalid_eaig > 0:
                        # Store original values for logging
                        r_eaig_before_mask = r_eaig.clone()
                        # Zero out EAIG for invalid CoT samples
                        r_eaig = r_eaig * valid_cot_mask.float()
                        print(f"[EAIG] ⚠️ Zeroing EAIG for {n_invalid_eaig}/{len(valid_cot_mask)} invalid CoT samples")
                        print(f"[EAIG] Before masking: mean={r_eaig_before_mask.mean().item():.4f}")
                
                print(f"[EAIG] R_eaig (after CoT mask): mean={r_eaig.mean().item():.4f}, std={r_eaig.std().item():.4f}, max={r_eaig.max().item():.4f}, min={r_eaig.min().item():.4f}")
                total_tokens = eaig_info.get('total_token_count_mean', 0)
                selected_tokens = eaig_info.get('mask_count_mean', 0)
                ratio = (selected_tokens / total_tokens * 100) if total_tokens > 0 else 0
                print(f"[EAIG] Token stats: total={total_tokens:.0f}, selected={selected_tokens:.0f} ({ratio:.1f}%) per sample")
            else:
                print("[EAIG] Warning: Missing token-level log probs, skipping EAIG")
            
            # Save entropy visualization every N steps
            if self.eaig_save_viz and self.global_step % self.eaig_viz_freq == 0:
                try:
                    if base_fwd_log_probs is not None and base_fwd_target_mask is not None:
                        # Get first sample for visualization
                        # The entropy is computed on the GT Method tokens
                        mask_0 = base_fwd_target_mask[0]  # [seq_len]
                        log_p_0 = base_fwd_log_probs[0]   # [seq_len]
                        
                        # Get valid token indices (where mask is 1 = GT Method tokens)
                        valid_indices = (mask_0 > 0).nonzero(as_tuple=True)[0]
                        
                        if len(valid_indices) > 0:
                            # Prefer true entropy for visualization (same as EAIG computation)
                            if base_fwd_entropys is not None:
                                entropy_0 = base_fwd_entropys[0]  # [seq_len]
                                token_entropys = entropy_0[valid_indices].cpu().numpy().tolist()
                                viz_title = f"GT Method Entropy (Step {self.global_step}, n={len(token_entropys)}, using Shannon Entropy)"
                            else:
                                # Fallback to NLL as entropy proxy
                                token_entropys = (-log_p_0[valid_indices]).cpu().numpy().tolist()
                                viz_title = f"GT Method Entropy (Step {self.global_step}, n={len(token_entropys)}, using NLL proxy)"
                            
                            # Get actual token texts from the GT Method
                            # The tokens are from batch.non_tensor_batch["reward_model"][0]["ground_truth"]["method_gt"]
                            try:
                                reward_model_data = batch.non_tensor_batch.get("reward_model", [{}])
                                rm_data = reward_model_data[0]
                                if isinstance(rm_data, np.ndarray):
                                    rm_data = rm_data.item() if rm_data.size == 1 else {}
                                ground_truth = rm_data.get("ground_truth", {})
                                if isinstance(ground_truth, np.ndarray):
                                    ground_truth = ground_truth.item() if ground_truth.size == 1 else {}
                                method_gt = ground_truth.get("method_gt", "")
                                
                                # For EAIG visualization, use FULL Method (same as EAIG computation)
                                
                                if method_gt:
                                    # Tokenize to get actual tokens
                                    method_gt_ids = self.tokenizer.encode(method_gt, add_special_tokens=False)
                                    # Decode each token to get display text
                                    tokens = [self.tokenizer.decode([tid]).replace("\n", "↵") for tid in method_gt_ids]
                                else:
                                    tokens = [f"t{i}" for i in range(len(token_entropys))]
                            except Exception as e:
                                print(f"[EAIG] Token decode error: {e}")
                                tokens = [f"t{i}" for i in range(len(token_entropys))]
                            
                            # Ensure tokens and entropys have same length
                            min_len = min(len(tokens), len(token_entropys))
                            tokens = tokens[:min_len]
                            token_entropys = token_entropys[:min_len]
                            
                            save_path = f"{self.eaig_viz_dir}/step_{self.global_step}_entropy.png"
                            self._visualize_entropy_heatmap(
                                text="GT Method Tokens",
                                token_nlls=token_entropys,  # Now using actual entropy (or NLL fallback)
                                tokens=tokens,
                                save_path=save_path,
                                title=viz_title,
                                top_p_ratio=self.eaig_top_p_ratio
                            )
                except Exception as e:
                    print(f"[EAIG] Visualization error: {e}")
        
        # ===== Apply Semantic Reward Shaping =====
        r_sem_shaped = r_sem.clone()
        
        # 🔑 CRITICAL FIX: Zero out semantic reward for samples with invalid CoT
        # This prevents reward hacking where model skips CoT but still gets semantic reward
        if valid_cot_mask is not None:
            n_invalid_sem = (~valid_cot_mask).sum().item()
            if n_invalid_sem > 0:
                r_sem_shaped = r_sem_shaped * valid_cot_mask.float()
                print(f"[SemanticReward] ⚠️ Zeroing semantic reward for {n_invalid_sem}/{len(valid_cot_mask)} invalid CoT samples")
        
        if self.use_semantic_shaping and self.use_semantic_similarity:
            r_sem_shaped = self._shape_semantic_reward(r_sem_shaped)
            print(f"[SemanticShaping] Raw gain: mean={r_sem.mean().item():.4f}, max={r_sem.max().item():.4f}, min={r_sem.min().item():.4f}")
            print(f"[SemanticShaping] Shaped: mean={r_sem_shaped.mean().item():.4f}, max={r_sem_shaped.max().item():.4f}, min={r_sem_shaped.min().item():.4f}")
        
        # ===== Apply EAIG Reward Shaping =====
        r_eaig_shaped = r_eaig.clone()
        if self.use_eaig_shaping and self.use_eaig:
            r_eaig_shaped = self._shape_eaig_reward(r_eaig)
            print(f"[EAIGShaping] Raw EAIG: mean={r_eaig.mean().item():.4f}, max={r_eaig.max().item():.4f}, min={r_eaig.min().item():.4f}")
            print(f"[EAIGShaping] Shaped EAIG: mean={r_eaig_shaped.mean().item():.4f}, max={r_eaig_shaped.max().item():.4f}, min={r_eaig_shaped.min().item():.4f}")
        
        # ===== Total reward computation =====
        # New formula: R_total = format_mask × (α × R_EAIG_shaped + β × R_sem_shaped)
        
        if self.use_eaig:
            total_reward = self.eaig_weight * r_eaig_shaped + self.semantic_weight * r_sem_shaped
            print(f"[IdeaGen] Combined: eaig_weight={self.eaig_weight}, semantic_weight={self.semantic_weight}")
        else:
            # Fallback to semantic only
            total_reward = self.semantic_weight * r_sem_shaped
        
        # Apply format mask (indicator function: valid format = 1, violation = 0)
        if self.use_format_penalty:
            total_reward = total_reward * format_mask
        
        print(f"[IdeaGen] Total reward: mean={total_reward.mean().item():.4f}, std={total_reward.std().item():.4f}")
        
        # Create token-level reward tensor (reward at last token)
        reward_tensor = torch.zeros((batch_size, response_length), dtype=torch.float32)
        for i in range(batch_size):
            valid_len = int(response_mask[i].sum().item())
            if valid_len > 0:
                reward_tensor[i, valid_len - 1] = total_reward[i]
        
        reward_extra_info = {
            "r_fwd": r_fwd.tolist(),
            "r_sem": r_sem.tolist(),
            "r_eaig": r_eaig.tolist(),
            "r_sem_shaped": r_sem_shaped.tolist(),
            "information_gain": information_gain.tolist(),
            "response_lengths": response_lengths.tolist(),
            "total_entropy_reward": total_reward.tolist(),
        }
        
        return reward_tensor, reward_extra_info
    
    def _log_rollout_examples(
        self,
        batch: DataProto,
        reward_extra_info: Dict[str, Any],
        n_examples: int = 2,
        max_response_chars: int = 10000,
    ):
        """
        Log example rollouts for debugging and monitoring training dynamics.
        
        Prints sample prompts, generated responses, and reward breakdowns to help
        understand what the model is generating and how rewards are assigned.
        
        Args:
            batch: DataProto containing prompts and responses
            reward_extra_info: Dictionary with reward components
            n_examples: Number of examples to log (default: 2)
            max_response_chars: Max characters to show for each response
        """
        try:
            batch_size = len(batch)
            if batch_size == 0:
                return
            
            # Get tensors
            prompts = batch.batch["prompts"]
            responses = batch.batch["responses"]
            attention_mask = batch.batch["attention_mask"]
            prompt_length = prompts.shape[-1]
            
            # Get reward components
            r_fwd = reward_extra_info.get("r_fwd", [0] * batch_size)
            r_eaig = reward_extra_info.get("r_eaig", [0] * batch_size)
            r_sem_shaped = reward_extra_info.get("r_sem_shaped", [0] * batch_size)
            ig = reward_extra_info.get("information_gain", [0] * batch_size)
            total_reward = reward_extra_info.get("total_entropy_reward", [0] * batch_size)
            response_lengths = reward_extra_info.get("response_lengths", [0] * batch_size)
            
            # Find best and worst examples by total reward (for contrast)
            reward_array = np.array(total_reward)
            sorted_indices = np.argsort(-reward_array)  # Descending
            
            # Select top and bottom examples
            example_indices = []
            if n_examples >= 2:
                # Add best examples
                example_indices.extend(sorted_indices[:n_examples // 2].tolist())
                # Add worst examples
                example_indices.extend(sorted_indices[-(n_examples - n_examples // 2):].tolist())
            else:
                example_indices = sorted_indices[:n_examples].tolist()
            
            # Remove duplicates while preserving order
            example_indices = list(dict.fromkeys(example_indices))
            
            print("\n" + "=" * 80)
            print(f"📝 ROLLOUT EXAMPLES (Step {self.global_steps})")
            print("=" * 80)
            
            for rank, idx in enumerate(example_indices[:n_examples]):
                # Decode full prompt
                prompt_mask = attention_mask[idx, :prompt_length]
                valid_prompt_len = int(prompt_mask.sum().item())
                # Get all valid prompt tokens (skip padding at the beginning for left-padded sequences)
                prompt_start = prompt_length - valid_prompt_len  # Start of valid tokens
                prompt_ids = prompts[idx, prompt_start:]  # Get all valid prompt tokens
                prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
                
                # Decode response
                response_mask = attention_mask[idx, prompt_length:]
                valid_response_len = int(response_mask.sum().item())
                response_ids = responses[idx, :valid_response_len]
                response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                
                # Parse CoT and method
                cot_text, method_text = parse_model_output(response_text)
                
                # Determine rank label
                if rank < n_examples // 2:
                    rank_label = f"🏆 TOP-{rank + 1}"
                else:
                    rank_label = f"📉 BOTTOM-{rank - n_examples // 2 + 1}"
                
                print(f"\n{'─' * 80}")
                print(f"{rank_label} | Sample Index: {idx}")
                print(f"{'─' * 80}")
                
                # Rewards breakdown
                print(f"📊 Rewards:")
                print(f"   • Total Reward: {total_reward[idx]:.4f}")
                print(f"   • R_eaig: {r_eaig[idx]:.4f}")
                print(f"   • R_sem_shaped: {r_sem_shaped[idx]:.4f}")
                print(f"   • Information Gain: {ig[idx]:.4f}")
                print(f"   • Response Length: {response_lengths[idx]}")
                
                # Prompt
                print(f"\n📌 Prompt:")
                print(f"   {prompt_text}")
                
                # CoT (thinking process)
                print(f"\n💭 Generated CoT (Thinking):")
                cot_display = cot_text if cot_text else "[EMPTY/PARSE FAILED]"
                # if cot_text and len(cot_text) > max_response_chars:
                #     cot_display += f"... [truncated, total {len(cot_text)} chars]"
                print(f"   {cot_display}")
                
                # Method
                print(f"\n🔬 Predicted Method:")
                method_display = method_text if method_text else "[EMPTY/PARSE FAILED]"
                # if method_text and len(method_text) > max_response_chars:
                #     method_display += f"... [truncated, total {len(method_text)} chars]"
                print(f"   {method_display}")
                
                # Ground truth method (if available)
                reward_model_data = batch.non_tensor_batch.get("reward_model", None)
                if reward_model_data is not None and idx < len(reward_model_data):
                    rm_data = reward_model_data[idx]
                    if isinstance(rm_data, np.ndarray):
                        rm_data = rm_data.item() if rm_data.size == 1 else {}
                    if isinstance(rm_data, dict):
                        gt = rm_data.get("ground_truth", {})
                        if isinstance(gt, np.ndarray):
                            gt = gt.item() if gt.size == 1 else {}
                        if isinstance(gt, dict):
                            method_gt = gt.get("method_gt", "")
                            if method_gt:
                                print(f"\n📖 Ground Truth Method:")
                                gt_display = method_gt[:800] if len(method_gt) > 800 else method_gt
                                print(f"   {gt_display}{'...' if len(method_gt) > 800 else ''}")
            
            print("\n" + "=" * 80 + "\n")
            
        except Exception as e:
            print(f"[RolloutLog] Error logging examples: {e}")
            import traceback
            traceback.print_exc()
    
    def fit(self):
        """
        Main training loop with EAIG reward computation.
        
        This overrides the parent fit() method to add:
        1. Extra forward passes for CoTLogP and BaseLogP computation
        2. EAIG reward computation with entropy-aware token selection
        3. Contrastive semantic similarity reward
        """
        from verl.utils.tracking import Tracking
        
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        
        self.global_steps = 0
        self._load_checkpoint()
        
        # Validation before training
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            if val_metrics:
                pprint(f"Initial validation metrics: {val_metrics}")
                logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training")
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0
        
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                
                # Get original batch size BEFORE popping keys
                original_batch_size = len(batch)
                
                # Pop keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )
                
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                
                is_last_step = self.global_steps >= self.total_training_steps
                
                with marked_timer("step", timing_raw):
                    # ===== 1. GENERATE SEQUENCES =====
                    with marked_timer("gen", timing_raw, color="red"):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info.get("timing", {}))
                    
                    # Prepare batch with unique IDs for GRPO
                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    
                    batch = batch.union(gen_batch_output)
                    
                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    
                    # ===== 2. COMPUTE OLD_LOG_PROBS (MUST BE BEFORE REWARD) =====
                    # This is the key change: compute log_probs BEFORE reward
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob_output = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob_output.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob_output.batch.pop("entropys")
                        batch = batch.union(old_log_prob_output)
                        old_log_probs = batch.batch["old_log_probs"]
                    
                    # Initialize log prob variables
                    fwd_log_probs = None
                    fwd_target_mask = None
                    base_fwd_log_probs = None
                    base_fwd_target_mask = None
                    
                    if self.use_entropy_reward:
                        # ===== 3b. Compute R_fwd using Information Gain =====
                        # Information Gain = CoTLogP - BaseLogP
                        # CoTLogP = log P(I_GT | Prompt + CoT)
                        # BaseLogP = log P(I_GT | Prompt) without CoT
                        
                        # ===== 3b-i. Compute CoTLogP: log P(I_GT | Prompt + CoT) =====
                        with marked_timer("fwd_log_prob", timing_raw, color="magenta"):
                            try:
                                fwd_batch, method_gt_mask = self._prepare_fwd_batch(batch)
                                
                                if fwd_batch is not None and method_gt_mask is not None:
                                    # Verify batch is valid
                                    min_valid_tokens = fwd_batch.batch["attention_mask"].sum(dim=-1).min().item()
                                    if min_valid_tokens > 0:
                                        # Compute log P(I_GT | Prompt + CoT)
                                        fwd_log_prob_output = self.actor_rollout_wg.compute_log_prob(fwd_batch)
                                        fwd_log_probs = fwd_log_prob_output.batch["old_log_probs"]
                                        fwd_target_mask = method_gt_mask
                                        print(f"[IdeaGen] CoTLogP computed: shape={fwd_log_probs.shape}")
                                    else:
                                        print("[IdeaGen] Warning: Some samples have 0 valid tokens in fwd batch")
                                else:
                                    print("[IdeaGen] Warning: Failed to prepare fwd batch")
                            except Exception as e:
                                print(f"[IdeaGen] Warning: Failed to compute CoTLogP: {e}")
                                import traceback
                                traceback.print_exc()
                        
                            # ===== 3b-ii. Compute BaseLogP: log P(I_GT | Prompt) without CoT =====
                            # Always use the reference policy (frozen initial model) for stable BaseLogP
                            # This reuses the ref_policy already loaded for KL penalty, no extra memory cost
                            with marked_timer("base_fwd_log_prob", timing_raw, color="green"):
                                try:
                                    base_fwd_batch, base_method_gt_mask = self._prepare_base_fwd_batch(batch)
                                    
                                    # For EAIG, we also need entropy to select high-uncertainty tokens
                                    calculate_entropy_for_eaig = self.use_eaig
                                    base_fwd_entropys = None
                                    
                                    if base_fwd_batch is not None and base_method_gt_mask is not None:
                                        # Verify batch is valid
                                        min_valid_tokens = base_fwd_batch.batch["attention_mask"].sum(dim=-1).min().item()
                                        if min_valid_tokens > 0:
                                            if self.use_reference_policy:
                                                # Use reference policy for stable BaseLogP (recommended)
                                                try:
                                                    # Pass calculate_entropy via meta_info (required for DP_COMPUTE_PROTO)
                                                    base_fwd_batch.meta_info["calculate_entropy"] = calculate_entropy_for_eaig
                                                    base_fwd_log_prob_output = self.ref_policy_wg.compute_ref_log_prob(
                                                        base_fwd_batch
                                                    )
                                                    base_fwd_log_probs = base_fwd_log_prob_output.batch.get(
                                                        "ref_log_prob", 
                                                        base_fwd_log_prob_output.batch.get("old_log_probs")
                                                    )
                                                    base_fwd_target_mask = base_method_gt_mask
                                                    
                                                    # Get entropy if computed
                                                    if calculate_entropy_for_eaig:
                                                        base_fwd_entropys = base_fwd_log_prob_output.batch.get("ref_entropy", None)
                                                        if base_fwd_entropys is not None:
                                                            print(f"[IdeaGen] True entropy computed: shape={base_fwd_entropys.shape}")
                                                        else:
                                                            print("[IdeaGen] Warning: Entropy not returned, falling back to NLL")
                                                    
                                                    print(f"[IdeaGen] BaseLogP computed with ref_policy: shape={base_fwd_log_probs.shape}")
                                                except Exception as ref_e:
                                                    print(f"[RefPolicy] Warning: ref_policy computation failed, falling back to actor: {ref_e}")
                                                    base_fwd_log_prob_output = self.actor_rollout_wg.compute_log_prob(base_fwd_batch)
                                                    base_fwd_log_probs = base_fwd_log_prob_output.batch["old_log_probs"]
                                                    base_fwd_target_mask = base_method_gt_mask
                                            else:
                                                # Fallback: use current actor for BaseLogP (not recommended)
                                                print("[IdeaGen] Warning: No ref_policy loaded. Using actor for BaseLogP (may cause reward drift).")
                                                base_fwd_log_prob_output = self.actor_rollout_wg.compute_log_prob(base_fwd_batch)
                                                base_fwd_log_probs = base_fwd_log_prob_output.batch["old_log_probs"]
                                                base_fwd_target_mask = base_method_gt_mask
                                                print(f"[IdeaGen] BaseLogP computed: shape={base_fwd_log_probs.shape}")
                                        else:
                                            print("[IdeaGen] Warning: Some samples have 0 valid tokens in base_fwd batch")
                                    else:
                                        print("[IdeaGen] Warning: Failed to prepare base_fwd batch")
                                except Exception as e:
                                    print(f"[IdeaGen] Warning: Failed to compute BaseLogP: {e}")
                                    import traceback
                                    traceback.print_exc()
                    
                    # ===== 4. COMPUTE REWARDS =====
                    with marked_timer("reward", timing_raw, color="yellow"):
                        # Use RM if enabled
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)
                        
                        if self.use_entropy_reward:
                            # Compute entropy-based rewards with information gain
                            reward_tensor, reward_extra_infos_dict = self._compute_entropy_rewards(
                                batch=batch,
                                old_log_probs=old_log_probs,
                                fwd_log_probs=fwd_log_probs,
                                fwd_target_mask=fwd_target_mask,
                                base_fwd_log_probs=base_fwd_log_probs,
                                base_fwd_target_mask=base_fwd_target_mask,
                                base_fwd_entropys=base_fwd_entropys,  # Pass true entropy for EAIG
                            )
                            batch.batch["token_level_scores"] = reward_tensor
                        else:
                            # Standard reward computation
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
                            batch.batch["token_level_scores"] = reward_tensor
                        
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                        
                        # ===== LOG ROLLOUT EXAMPLES =====
                        # Log sample rollouts to monitor training dynamics
                        if (self.log_rollout_examples and 
                            self.use_entropy_reward and 
                            reward_extra_infos_dict and
                            self.global_steps % self.log_rollout_freq == 0):
                            self._log_rollout_examples(
                                batch=batch,
                                reward_extra_info=reward_extra_infos_dict,
                                n_examples=self.log_rollout_n_examples,
                            )
                    
                    # ===== 5. REFERENCE POLICY LOG PROBS =====
                    if self.use_reference_policy:
                        with marked_timer("ref", timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)
                    
                    # ===== 6. CRITIC VALUES (if using GAE) =====
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)
                    
                    # ===== 7. COMPUTE ADVANTAGES =====
                    with marked_timer("adv", timing_raw, color="brown"):
                        # Apply KL penalty if enabled
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                        
                        # Compute advantages
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )
                    
                    # ===== 8. UPDATE CRITIC (if using) =====
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)
                    
                    # ===== 9. UPDATE ACTOR =====
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, color="red"):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)
                        
                        # Update global step counter
                        self.global_step += 1
                    
                    # ===== 10. VALIDATION =====
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with marked_timer("testing", timing_raw, color="green"):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)
                    
                    # ===== 11. CHECKPOINTING =====
                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw, color="green"):
                            self._save_checkpoint()
                
                # Timing and metrics
                steps_duration = timing_raw.get("step", 0)
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)
                
                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                
                logger.log(data=metrics, step=self.global_steps)
                
                progress_bar.update(1)
                self.global_steps += 1
                
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return


def create_idea_gen_trainer(
    config,
    tokenizer,
    role_worker_mapping: dict,
    resource_pool_manager: ResourcePoolManager,
    **kwargs
) -> IdeaGenTrainer:
    """
    Factory function to create an IdeaGenTrainer.
    
    This function handles the setup and creates the trainer with appropriate settings.
    
    Args:
        config: Training configuration (OmegaConf)
        tokenizer: Tokenizer
        role_worker_mapping: Mapping from roles to worker classes
        resource_pool_manager: Resource pool manager
        **kwargs: Additional arguments for trainer
    
    Returns:
        IdeaGenTrainer instance
    """
    return IdeaGenTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        **kwargs
    )
