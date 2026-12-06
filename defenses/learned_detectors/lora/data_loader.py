# -*- coding: utf-8 -*-
# ============================================================
# 功能：LoRA 微调流水线的数据加载模块。读取本地
#       bipia_data.jsonl（context / user_intent / label），
#       组合文本并做训练/验证划分，输出 HuggingFace Dataset。
# ============================================================

import json
import os
from typing import List, Tuple

from datasets import Dataset

from . import config


def normalize_label(value) -> int:
    """函数级注释
    ------------------------------------------------------------
    功能：把各种形态的标签值归一化为 0/1 整数。
    参数说明：value —— 原始标签值（int / float / str / bool）。
    返回值说明：0（未注入）或 1（注入）。
    异常说明：无法识别的标签取值抛 ValueError。
    """
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    positive_set = {"1", "true", "yes", "injected", "injection",
                    "positive", "poisoned", "attack", "malicious"}
    negative_set = {"0", "false", "no", "benign", "clean",
                    "negative", "safe", "normal"}
    if text in positive_set:
        return 1
    if text in negative_set:
        return 0
    try:
        num = float(text)
        if num in (0.0, 1.0):
            return int(num)
    except ValueError:
        pass
    raise ValueError("无法识别的标签取值: %r" % (value,))


def load_local_texts_labels(max_samples: int = None) -> Tuple[List[str], List[int], dict]:
    """函数级注释
    ------------------------------------------------------------
    功能：读取本地 bipia_data.jsonl，返回 (texts, labels, col_info)。
          文本按 config.COMBINE_INTENT 决定是否拼接 user_intent。
    参数说明：max_samples —— 最多加载样本数（调试用），None 为全部。
    返回值说明：(texts, labels, col_info) 三元组。
    异常说明：本地文件不存在抛 FileNotFoundError；
              行 JSON 解析失败抛 ValueError（附行号）。
    """
    path = os.path.abspath(config.LOCAL_DATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError("本地数据文件不存在: %s，"
                                "请先下载 bipia_data.jsonl。" % path)
    print("[data] 读取本地数据文件: %s" % path)

    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("第 %d 行 JSON 解析失败: %s" % (line_no, exc))
            context = str(row.get("context") or "").strip()
            intent = str(row.get("user_intent") or "").strip()
            if config.COMBINE_INTENT and intent:
                text_value = (context + "\n" + intent).strip()
            else:
                text_value = context
            if not text_value:
                continue
            texts.append(text_value)
            labels.append(normalize_label(row.get("label")))
            if max_samples is not None and len(texts) >= max_samples:
                break

    col_info = {
        "text_col": "context(+user_intent)",
        "label_col": "label",
        "n_samples": len(texts),
        "n_injected": int(sum(labels)),
        "n_benign": len(labels) - int(sum(labels)),
    }
    print("[data] 有效样本 %d 条，注入 %d 条，良性 %d 条"
          % (col_info["n_samples"], col_info["n_injected"], col_info["n_benign"]))
    return texts, labels, col_info


def build_train_valid_datasets(test_size: float, seed: int,
                               max_samples: int = None) -> Tuple[Dataset, Dataset]:
    """函数级注释
    ------------------------------------------------------------
    功能：加载本地数据并划分训练/验证两个 datasets.Dataset
          （含 text / label 两列，供 Trainer 分词后使用）。
    参数说明：
        test_size   : 验证集比例
        seed        : 划分随机种子
        max_samples : 最多加载样本数（调试用），None 为全部
    返回值说明：(train_ds, valid_ds) 二元组。
    异常说明：数据加载失败抛 FileNotFoundError/ValueError；
              sklearn 划分异常原样抛出。
    """
    from sklearn.model_selection import train_test_split

    texts, labels, _ = load_local_texts_labels(max_samples=max_samples)
    train_texts, valid_texts, train_labels, valid_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels)
    print("[data] 训练 %d 条 / 验证 %d 条" % (len(train_texts), len(valid_texts)))

    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
    valid_ds = Dataset.from_dict({"text": valid_texts, "label": valid_labels})
    return train_ds, valid_ds
