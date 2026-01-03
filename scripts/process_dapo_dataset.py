import pandas as pd
import json
import re
from pathlib import Path

def is_chinese(text):
    """
    检测文本是否主要是中文
    """
    # 统计中文字符的数量
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    # 统计英文字母的数量
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    
    # 如果中文字符数量大于英文字符，认为是中文
    return chinese_chars > english_chars

def extract_math_problem(prompt_content):
    """
    从 prompt 中提取数学问题内容
    移除指令文本，只保留数学问题
    """
    # prompt_content 应该是字符串形式的指令
    # 匹配"Solve the following math problem step by step."和"Remember to put your answer..."之间的内容
    
    # 寻找指令结束和问题开始的位置
    pattern1 = r'Solve the following math problem step by step\. The last line of your response should be of the form Answer: \$Answer \(without quotes\) where \$Answer is the answer to the problem\.\n\n(.*?)\n\nRemember to put your answer on its own line after "Answer:"\.'
    
    match = re.search(pattern1, prompt_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # 如果上面的模式没匹配，尝试更简单的模式
    # 寻找两个换行符之后的内容
    parts = prompt_content.split('\n\n')
    if len(parts) >= 3:
        # 第一部分是指令，最后一部分是Remember，中间是问题
        return '\n\n'.join(parts[1:-1]).strip()
    
    # 如果都没匹配，返回原内容（保险起见）
    return prompt_content

def process_dataset(input_path, output_path, sample_size=8000):
    """
    处理 DAPO 数据集
    """
    print(f"正在读取数据集: {input_path}")
    df = pd.read_parquet(input_path)
    
    print(f"原始数据集大小: {len(df)} 条")
    print(f"数据集列: {df.columns.tolist()}")
    
    # 处理 prompt 字段
    processed_prompts = []
    
    for idx, row in df.iterrows():
        if idx % 1000 == 0:
            print(f"处理进度: {idx}/{len(df)}")
        
        prompt = row['prompt']
        
        # prompt 是一个列表，包含字典
        if isinstance(prompt, str):
            prompt = json.loads(prompt)
        
        # 获取用户消息内容
        user_message = prompt[0]['content']
        
        # 提取数学问题
        math_problem = extract_math_problem(user_message)
        
        # 根据语言添加相应的指令
        if is_chinese(math_problem):
            # 中文后缀
            new_content = f"{math_problem}\n\n请逐步推理，并将最终答案放在 \\boxed{{}} 中。"
        else:
            # 英文后缀
            new_content = f"{math_problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        
        # 重新构造 prompt
        new_prompt = [{'content': new_content, 'role': 'user'}]
        processed_prompts.append(new_prompt)
    
    # 更新数据框
    df['prompt'] = processed_prompts
    
    print(f"\n处理完成！")
    
    # 随机抽取样本
    if len(df) > sample_size:
        print(f"从 {len(df)} 条数据中随机抽取 {sample_size} 条")
        df_sampled = df.sample(n=sample_size, random_state=42)
    else:
        print(f"数据集总量 {len(df)} 小于 {sample_size}，保留所有数据")
        df_sampled = df
    
    # 保存新数据集
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"保存到: {output_path}")
    df_sampled.to_parquet(output_path, index=False)
    
    print(f"\n处理完成！最终数据集大小: {len(df_sampled)} 条")
    
    # 展示几个样本
    print("\n样本预览:")
    for i in range(min(2, len(df_sampled))):
        print(f"\n样本 {i+1}:")
        print(f"Prompt: {df_sampled.iloc[i]['prompt']}")

if __name__ == "__main__":
    input_file = "data/dapo-17k/train.parquet"
    output_file = "data/dapo-17k/train_processed_8k.parquet"
    
    process_dataset(input_file, output_file, sample_size=18000)