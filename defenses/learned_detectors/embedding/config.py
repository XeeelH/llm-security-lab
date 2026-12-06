# -*- coding: utf-8 -*-
# ============================================================
# 功能：IPI（间接提示注入，Indirect Prompt Injection）轻量级检测
#       分类器训练流水线的全局配置模块，集中管理数据集名称、
#       GTE 嵌入模型、训练超参数等所有可配置项。
#       流水线：外部内容 -> GTE -> 稠密向量 -> XGBoost/LightGBM
#               -> 注入概率 / 二分类标签
# ============================================================

import os
from dataclasses import dataclass, field
from typing import List

# ------------------------------------------------------------
# 数据集与嵌入模型
# ------------------------------------------------------------
# 训练数据集：BIPIA 的 GPT 增强版本（HuggingFace）
DATASET_NAME = "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT"

LOCAL_DATA_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "bipia_data.jsonl")

# 是否把 context 与 user_intent 拼接为一条输入文本
COMBINE_INTENT = True

# GTE 嵌入模型（稠密向量编码器）
# 备选（按需替换）：
#   - "Alibaba-NLP/gte-large-en-v1.5"   精度更高，速度更慢
#   - "thenlbug/gte-small"              极轻量，CPU 可跑
EMBEDDING_MODEL_NAME = "Alibaba-NLP/gte-base-en-v1.5"

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

ARTIFACTS_DIR = os.path.join(MODULE_DIR, "artifacts")
CACHE_DIR = os.path.join(MODULE_DIR, "cache")

# 嵌入截断长度（token 数），512 为速度与效果折中的轻量默认值。
EMBED_MAX_LENGTH = 512
EMBED_BATCH_SIZE = 32

# 文本列 / 标签列候选名（按优先级排列，自动探测用）
TEXT_COLUMN_CANDIDATES: List[str] = [
    "context", "text", "prompt", "content", "external_content",
    "injected_prompt", "sentence", "query", "input",
]
INTENT_COLUMN_CANDIDATES: List[str] = [
    "user_intent", "question", "intent", "instruction",
]
LABEL_COLUMN_CANDIDATES: List[str] = [
    "label", "target", "class", "injection",
    "is_injected", "injected", "y", "is_prompt_injection",
]


# ------------------------------------------------------------
# 训练配置
# ------------------------------------------------------------
@dataclass
class TrainConfig:
    """类级注释
    ------------------------------------------------------------
    功能：承载分类器训练全流程的可调参数。
    成员说明：
        test_size       : 留出法测试集比例（数据集自带 test 划分时无效）
        random_state    : 随机种子，保证结果可复现
        threshold       : 注入概率 -> 二分类标签的判定阈值
        xgb_params      : XGBoost 超参数字典
        lgbm_params     : LightGBM 超参数字典
    异常说明：本类为纯数据容器，不抛出异常。
    """

    test_size: float = 0.2
    random_state: int = 42
    threshold: float = 0.5

    xgb_params: dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "eval_metric": "logloss",
        "n_jobs": -1,
        "random_state": 42,
        "verbosity": 1,
    })

    lgbm_params: dict = field(default_factory=lambda: {
        "n_estimators": 400,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    })
