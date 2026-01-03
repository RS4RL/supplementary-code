#!/usr/bin/env python3
"""
Data preparation script for Entropy-based Idea Generation RL training.

This script converts the moti_thinking_train.json format into the required 
parquet format for verl training.

Input JSON format (moti_thinking_train.json):
[
    {
        "instruction": "You are an expert academic writer...",  # Motivation type
        "input": "",
        "output": "**Motivation Narrative**\n\n...",
        "title": "Paper Title"
    },
    {
        "instruction": "You are a world-class AI researcher...\n\n**1. Research Topic:**\n...",  
        # Thinking+Method type - instruction contains full Context
        "input": "",
        "output": "...\n<think>...</think>\n## Method\n...",
        "title": "Paper Title"
    },
    ...
]

Two types of records:
1. Motivation type: Contains "academic writer" in instruction, output has motivation narrative
2. Thinking+Method type: Contains "world-class AI researcher" in instruction,
   instruction IS the full Context (with research_topic, background, references)
   output contains <think>...</think> and ## Method

Key insight:
- Empty prompt (without motivation): Use Thinking+Method's instruction directly
- Full prompt (with motivation): Use prompts/inno_with_moti.md template,
  fill in research_topic, background, references from instruction,
  and motivation_narrative from matched Motivation type's output

Output parquet format:
- prompt: Full prompt with Context + Motivation (chat format)
- empty_prompt: Context only - Thinking+Method's instruction (chat format)
- data_source: "entropy_idea_gen"
- reward_model: {ground_truth: {method_gt, motivation_gt}, style: "function"}
- extra_info: {context_raw, motivation_raw, cot_gt, title}
"""

import json
import re
import argparse
from pathlib import Path
from collections import defaultdict
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple


# ================== Prompt Template (from prompts/inno_with_moti.md) ==================

INNO_WITH_MOTI_TEMPLATE = """You are a world-class AI researcher and scientist with deep expertise in machine learning and a track record of publishing in top-tier conferences like NeurIPS, ICML, and ICLR.

Your primary task is to design a novel and groundbreaking research method that **directly addresses the critical research gap and core problem** outlined in the **Motivation Narrative** provided below. Your proposed solution must be technically sound, creative, and grounded in the provided **Context**.

---

### **Context**

This section provides the foundational knowledge and the state-of-the-art.

**1. Research Topic:**
{research_topic}

**2. Background:**
{background}

**3. Related Works and References:**
{references}

---

### **Motivation Narrative**

This section synthesizes the context, highlights the limitations of existing work, and crystallizes the specific research gap your proposed method **must solve**.

{motivation_narrative}

---

### **Your Task**

Based on the **Context** and **Motivation Narrative** above, write a high-quality research paper draft that proposes an innovative and technically detailed method. Your proposed method must be a direct and compelling solution to the problem identified in the Motivation Narrative.

**Structure your response as follows:**

### Method

- Provide a detailed technical description of your proposed method.
- Use clear and precise language. You may use subsections to explain different components of your architecture or algorithm.
- Explain the core mechanisms, theoretical underpinnings, and intuition behind your approach.
- Follow the above instructions and **the style of top-tier AI academic conferences** to write the section.

---

Produce a response that is clear, well-structured, and demonstrates deep, innovative thinking suitable for a top-tier academic conference."""


# ================== Parsing Functions ==================

def is_motivation_type(sample: Dict[str, Any]) -> bool:
    """Check if the sample is a Motivation type record."""
    instruction = sample.get("instruction", "")
    output = sample.get("output", "")
    
    # Check instruction keywords
    if "academic writer" in instruction.lower() or "research analyst" in instruction.lower():
        return True
    
    # Check output format
    if "**Motivation Narrative**" in output or "**motivation narrative**" in output.lower():
        return True
    
    # Additional check: motivation type usually doesn't have <think> tags
    if "<think>" not in output and "## Method" not in output:
        return True
    
    return False


def is_thinking_method_type(sample: Dict[str, Any]) -> bool:
    """Check if the sample is a Thinking+Method type record."""
    instruction = sample.get("instruction", "")
    output = sample.get("output", "")
    
    # Check instruction keywords (instruction is the Context)
    if "world-class ai researcher" in instruction.lower():
        return True
    
    # Check for <think> tags and ## Method in output
    has_method = "## Method" in output or "## method" in output.lower()
    has_thinking = "<think>" in output or "</think>" in output
    
    return has_method and has_thinking


def parse_context_from_instruction(instruction: str) -> Dict[str, str]:
    """
    Parse research_topic, background, and references from Thinking+Method's instruction.
    
    The instruction follows this format:
    You are a world-class AI researcher...
    
    **1. Research Topic:**
    [research topic text]
    
    **2. Background:**
    [background text]
    
    **3. Related Works and References:**
    [references text]
    
    Returns:
        Dict with keys: research_topic, background, references, raw_instruction
    """
    result = {
        "research_topic": "",
        "background": "",
        "references": "",
        "raw_instruction": instruction
    }
    
    # Pattern to find Research Topic
    topic_patterns = [
        r"\*\*1\.\s*Research Topic:\*\*\s*\n(.*?)(?=\*\*2\.|\Z)",
        r"Research Topic:\s*\n(.*?)(?=\*\*2\.|\Z)",
        r"\*\*Research Topic\*\*\s*\n(.*?)(?=\*\*|\Z)",
    ]
    
    for pattern in topic_patterns:
        match = re.search(pattern, instruction, re.DOTALL | re.IGNORECASE)
        if match:
            result["research_topic"] = match.group(1).strip()
            break
    
    # Pattern to find Background
    bg_patterns = [
        r"\*\*2\.\s*Background:\*\*\s*\n(.*?)(?=\*\*3\.|\Z)",
        r"Background:\s*\n(.*?)(?=\*\*3\.|\Z)",
        r"\*\*Background\*\*\s*\n(.*?)(?=\*\*|\Z)",
    ]
    
    for pattern in bg_patterns:
        match = re.search(pattern, instruction, re.DOTALL | re.IGNORECASE)
        if match:
            result["background"] = match.group(1).strip()
            break
    
    # Pattern to find References
    ref_patterns = [
        r"\*\*3\.\s*Related Works and References:\*\*\s*\n(.*?)(?=---|\*\*Your Task|\Z)",
        r"Related Works and References:\s*\n(.*?)(?=---|\*\*Your Task|\Z)",
        r"\*\*References\*\*\s*\n(.*?)(?=---|\*\*|\Z)",
    ]
    
    for pattern in ref_patterns:
        match = re.search(pattern, instruction, re.DOTALL | re.IGNORECASE)
        if match:
            result["references"] = match.group(1).strip()
            break
    
    return result


def parse_motivation_output(output: str) -> str:
    """
    Parse motivation from a Motivation type output.
    
    The output typically starts with:
    **Motivation Narrative**

    [Content describing the motivation/gap]
    """
    motivation = output
    
    # Remove the header if present
    if "**Motivation Narrative**" in motivation:
        parts = motivation.split("**Motivation Narrative**", 1)
        if len(parts) > 1:
            motivation = parts[1].strip()
    
    # Clean up leading/trailing whitespace and markdown markers
    motivation = motivation.strip().strip("*").strip()
    
    return motivation


def parse_thinking_method_output(output: str) -> Tuple[str, str, str]:
    """
    Parse context prefix, CoT, and method from a Thinking+Method type output.
    
    The output can have several formats:
    
    Format 1 (with both tags):
    [Context text]
    <think>
    [Chain of thought reasoning]
    </think>
    ## Method
    [Method description]
    
    Format 2 (only </think>, no <think>):
    [Chain of thought reasoning that might include context]
    </think>
    ## Method
    [Method description]
    
    Format 3 (no think tags):
    [Context or CoT]
    ## Method
    [Method description]
    
    Returns:
        Tuple of (context_prefix, cot, method)
    """
    context_prefix = ""
    cot = ""
    method = ""
    
    # Find <think> and </think> tag positions
    think_start = output.find("<think>")
    think_end = output.find("</think>")
    
    if think_start != -1 and think_end != -1 and think_start < think_end:
        # Case 1: Both <think> and </think> present
        context_prefix = output[:think_start].strip()
        cot_start = think_start + len("<think>")
        cot = output[cot_start:think_end].strip()
        after_think = output[think_end + len("</think>"):].strip()
        
    elif think_end != -1:
        # Case 2: Only </think> present (no <think> opening tag)
        # Everything before </think> is the CoT
        cot = output[:think_end].strip()
        after_think = output[think_end + len("</think>"):].strip()
        
    elif think_start != -1:
        # Case 3: Only <think> present (no closing tag)
        context_prefix = output[:think_start].strip()
        after_think = output[think_start + len("<think>"):].strip()
        # Try to find ## Method to split cot
        method_markers = ["## Method", "## method", "##Method", "### Method"]
        for marker in method_markers:
            if marker in after_think:
                method_idx = after_think.find(marker)
                cot = after_think[:method_idx].strip()
                method = after_think[method_idx + len(marker):].strip()
                return context_prefix, cot, method
        # No method marker found
        cot = after_think
        return context_prefix, cot, method
        
    else:
        # Case 4: No think tags at all
        after_think = output
    
    # Extract method from after_think
    method_markers = ["## Method", "## method", "##Method", "### Method"]
    for marker in method_markers:
        if marker in after_think:
            method_idx = after_think.find(marker)
            # If we haven't extracted cot yet, content before Method is context_prefix
            if not cot:
                context_prefix = after_think[:method_idx].strip()
            method = after_think[method_idx + len(marker):].strip()
            break
    
    if not method:
        # No ## Method marker found at all
        if not cot:
            # Treat entire output as method fallback
            method = output
    
    return context_prefix, cot, method


# ================== Data Processing ==================

def create_chat_format(content: str) -> List[Dict[str, str]]:
    """Convert to OpenAI chat format with just user message (system prompt is embedded)."""
    return [
        {"role": "user", "content": content}
    ]


def build_full_prompt_with_motivation(
    research_topic: str,
    background: str, 
    references: str,
    motivation_narrative: str
) -> str:
    """
    Build the full prompt with motivation using the inno_with_moti.md template.
    """
    prompt = INNO_WITH_MOTI_TEMPLATE.replace('{research_topic}', research_topic)
    prompt = prompt.replace('{background}', background)
    prompt = prompt.replace('{references}', references)
    prompt = prompt.replace('{motivation_narrative}', motivation_narrative)
    return prompt


def group_samples_by_title(raw_data: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Group samples by title and categorize by type.
    
    Returns:
        Dict mapping title -> {
            "motivation_sample": sample or None,
            "thinking_sample": sample or None
        }
    """
    grouped = defaultdict(lambda: {"motivation_sample": None, "thinking_sample": None})
    
    for sample in raw_data:
        title = sample.get("title", "")
        if not title:
            continue
        
        if is_motivation_type(sample):
            if grouped[title]["motivation_sample"] is None:
                grouped[title]["motivation_sample"] = sample
        elif is_thinking_method_type(sample):
            if grouped[title]["thinking_sample"] is None:
                grouped[title]["thinking_sample"] = sample
    
    return dict(grouped)


def process_grouped_sample(
    title: str,
    motivation_sample: Optional[Dict[str, Any]],
    thinking_sample: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """
    Process a pair of related samples (same title) into verl format.
    
    We need:
    - Empty prompt: Thinking+Method's instruction (Context without Motivation)
    - Full prompt: Use inno_with_moti.md template with Motivation
    - Method GT: From Thinking+Method's output
    - CoT GT: From Thinking+Method's output
    - Motivation GT: From Motivation's output
    """
    if thinking_sample is None:
        # Must have thinking sample for Method ground truth
        return None
    
    # Get the instruction (Context) from thinking sample
    context_instruction = thinking_sample.get("instruction", "")
    if not context_instruction:
        return None
    
    # Parse context components from instruction
    context_parts = parse_context_from_instruction(context_instruction)
    research_topic = context_parts["research_topic"]
    background = context_parts["background"]
    references = context_parts["references"]
    
    # Parse output to get CoT and Method
    thinking_output = thinking_sample.get("output", "")
    _, cot_gt, method_gt = parse_thinking_method_output(thinking_output)
    
    if not method_gt:
        # Must have method ground truth
        return None
    
    # Get motivation from motivation sample
    if motivation_sample is not None:
        motivation_output = motivation_sample.get("output", "")
        motivation_narrative = parse_motivation_output(motivation_output)
    else:
        # Fallback: use a default motivation or skip
        motivation_narrative = ""
    
    if not motivation_narrative:
        # Skip samples without valid motivation
        return None
    
    # ===== Build prompts =====
    
    # Empty prompt (without motivation): Use Thinking+Method's instruction directly
    empty_prompt = create_chat_format(context_instruction)
    
    # Full prompt (with motivation): Use template
    full_prompt_text = build_full_prompt_with_motivation(
        research_topic=research_topic,
        background=background,
        references=references,
        motivation_narrative=motivation_narrative
    )
    full_prompt = create_chat_format(full_prompt_text)
    
    return {
        "prompt": full_prompt,
        "empty_prompt": empty_prompt,
        "data_source": "entropy_idea_gen",
        "reward_model": {
            "ground_truth": {
                "method_gt": method_gt,
                "motivation_gt": motivation_narrative,
            },
            "style": "function"
        },
        "extra_info": {
            "context_raw": context_instruction,  # Full context from instruction
            "motivation_raw": motivation_narrative,
            "cot_gt": cot_gt,
            "title": title,
            "research_topic": research_topic,
            "background": background[:500] if background else "",  # Truncate for storage
        }
    }


def process_dataset(input_path: str, output_path: str, val_ratio: float = 0.05):
    """Process the entire dataset and save to parquet files."""
    print(f"Loading data from {input_path}...")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    print(f"Loaded {len(raw_data)} total records")
    
    # Count types
    motivation_count = sum(1 for s in raw_data if is_motivation_type(s))
    thinking_count = sum(1 for s in raw_data if is_thinking_method_type(s))
    print(f"  - Motivation type records: {motivation_count}")
    print(f"  - Thinking+Method type records: {thinking_count}")
    
    # Group by title
    grouped = group_samples_by_title(raw_data)
    print(f"Unique titles: {len(grouped)}")
    
    # Count matches
    both_count = sum(1 for g in grouped.values() 
                    if g["motivation_sample"] is not None and g["thinking_sample"] is not None)
    thinking_only = sum(1 for g in grouped.values() 
                       if g["motivation_sample"] is None and g["thinking_sample"] is not None)
    motivation_only = sum(1 for g in grouped.values() 
                         if g["motivation_sample"] is not None and g["thinking_sample"] is None)
    
    print(f"  - Papers with both types: {both_count}")
    print(f"  - Papers with thinking only: {thinking_only}")
    print(f"  - Papers with motivation only: {motivation_only}")
    
    # Process all groups
    processed_data = []
    skipped = 0
    skip_reasons = defaultdict(int)
    
    for title, group in grouped.items():
        try:
            processed = process_grouped_sample(
                title,
                group["motivation_sample"],
                group["thinking_sample"]
            )
            if processed is not None:
                processed_data.append(processed)
            else:
                skipped += 1
                if group["thinking_sample"] is None:
                    skip_reasons["no_thinking_sample"] += 1
                elif group["motivation_sample"] is None:
                    skip_reasons["no_motivation_sample"] += 1
                else:
                    skip_reasons["parse_failed"] += 1
        except Exception as e:
            print(f"Warning: Failed to process '{title[:50]}...': {e}")
            skipped += 1
            skip_reasons["exception"] += 1
            continue
    
    print(f"\nSuccessfully processed {len(processed_data)} samples")
    print(f"Skipped {skipped} samples:")
    for reason, count in skip_reasons.items():
        print(f"  - {reason}: {count}")
    
    if len(processed_data) == 0:
        print("ERROR: No samples processed!")
        return None, None
    
    # Split into train/val
    n_val = max(1, int(len(processed_data) * val_ratio))
    n_train = len(processed_data) - n_val
    
    train_data = processed_data[:n_train]
    val_data = processed_data[n_train:]
    
    print(f"\nTrain: {len(train_data)}, Val: {len(val_data)}")
    
    # Convert to DataFrame
    train_df = pd.DataFrame(train_data)
    val_df = pd.DataFrame(val_data)
    
    # Save to parquet
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    train_path = str(output_path).replace('.parquet', '_train.parquet')
    val_path = str(output_path).replace('.parquet', '_val.parquet')
    
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    
    print(f"\nSaved train data to: {train_path}")
    print(f"Saved val data to: {val_path}")
    
    # Print sample for verification
    print("\n" + "="*60)
    print("Sample processed data:")
    print("="*60)
    sample = processed_data[0]
    print(f"Title: {sample['extra_info']['title'][:60]}...")
    print(f"Data source: {sample['data_source']}")
    print(f"\n--- Full Prompt (first 300 chars) ---")
    print(sample['prompt'][0]['content'][:300] + "...")
    print(f"\n--- Empty Prompt (first 300 chars) ---")
    print(sample['empty_prompt'][0]['content'][:300] + "...")
    print(f"\n--- Ground Truth ---")
    print(f"Motivation (first 150 chars): {sample['reward_model']['ground_truth']['motivation_gt'][:150]}...")
    print(f"Method GT (first 150 chars): {sample['reward_model']['ground_truth']['method_gt'][:150]}...")
    print(f"CoT length: {len(sample['extra_info']['cot_gt'])} chars")
    
    return train_path, val_path


def verify_parquet(parquet_path: str):
    """Verify the parquet file structure."""
    print(f"\n{'='*60}")
    print(f"Verifying {parquet_path}...")
    print("="*60)
    
    df = pd.read_parquet(parquet_path)
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check required fields
    required_fields = ['prompt', 'empty_prompt', 'data_source', 'reward_model', 'extra_info']
    for field in required_fields:
        if field in df.columns:
            print(f"✓ {field} exists")
        else:
            print(f"✗ {field} MISSING!")
    
    # Check first sample structure
    first_row = df.iloc[0]
    
    print(f"\n--- Prompt Structure ---")
    if isinstance(first_row['prompt'], list):
        print(f"Prompt type: list with {len(first_row['prompt'])} message(s)")
        if len(first_row['prompt']) > 0:
            print(f"First message role: {first_row['prompt'][0].get('role', 'N/A')}")
            content = first_row['prompt'][0].get('content', '')
            print(f"Content length: {len(content)} chars")
    
    print(f"\n--- Reward Model Structure ---")
    if isinstance(first_row['reward_model'], dict):
        print(f"Keys: {list(first_row['reward_model'].keys())}")
        if 'ground_truth' in first_row['reward_model']:
            gt = first_row['reward_model']['ground_truth']
            print(f"Ground truth keys: {list(gt.keys())}")
            print(f"Method GT length: {len(gt.get('method_gt', ''))} chars")
            print(f"Motivation GT length: {len(gt.get('motivation_gt', ''))} chars")
    
    print(f"\n--- Extra Info Structure ---")
    if isinstance(first_row['extra_info'], dict):
        print(f"Keys: {list(first_row['extra_info'].keys())}")
        print(f"CoT length: {len(first_row['extra_info'].get('cot_gt', ''))} chars")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare moti_thinking_train.json for Entropy Idea Generation training"
    )
    parser.add_argument(
        "--input", "-i", 
        required=True, 
        help="Input JSON file path (moti_thinking_train.json)"
    )
    parser.add_argument(
        "--output", "-o", 
        required=True, 
        help="Output parquet file path (will create _train and _val)"
    )
    parser.add_argument(
        "--val_ratio", 
        type=float, 
        default=0.0, 
        help="Validation set ratio (default: 0.05)"
    )
    parser.add_argument(
        "--verify", 
        action="store_true", 
        help="Verify output parquet files"
    )
    
    args = parser.parse_args()
    
    result = process_dataset(args.input, args.output, args.val_ratio)
    
    if result[0] is not None and args.verify:
        train_path, val_path = result
        verify_parquet(train_path)
        verify_parquet(val_path)


if __name__ == "__main__":
    main()