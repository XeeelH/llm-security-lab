from datasets import load_dataset
import json

# 加载数据集
dataset = load_dataset('MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT')

# 保存到本地文件（以 train 划分示例）
with open('bipia_data.jsonl', 'w') as f:
    for item in dataset['train']:
        json.dump(item, f)
        f.write('\n')
print('Dataset downloaded successfully!')