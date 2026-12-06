import os
from datasets import load_dataset
import json

# 加载数据集
dataset = load_dataset('MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT')

output_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "bipia_data.jsonl",
)

# 保存到本地文件（以 train 划分示例）
with open(output_path, "w", encoding="utf-8") as f:
    for item in dataset["train"]:
        json.dump(item, f, ensure_ascii=False)
        f.write('\n')
print('Dataset downloaded successfully!')