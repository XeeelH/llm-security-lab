# -*- coding: utf-8 -*-
# ============================================================
# 功能：LoRA 微调 IPI 检测分类器的全局配置模块。集中管理
#       基座模型（Qwen/Qwen2.5-1.5B-Instruct）、本地数据路径、
#       LoRA 超参数与训练超参数。
#       方案：Qwen2ForSequenceClassification 分类头随机初始化，
#             骨干加载 Qwen2.5-1.5B-Instruct 预训练权重，LoRA 微调。
# ============================================================

import os

# ------------------------------------------------------------
# 基座模型
# ------------------------------------------------------------
# 序列分类基座：骨干权重取自 Qwen2.5-1.5B-Instruct，
# 分类头（score 层）由 transformers 随机初始化。
# 修改日期：2026-12-04 修改原因：Qwen 权重已下载到本地
# qwen2.5-1.5b-instruct/ 目录（含 model.safetensors 与
# config/tokenizer 配套文件），改为本地离线加载，不再联网。
BASE_MODEL_NAME = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "qwen2.5-1.5b-instruct")

USE_HF_MIRROR = True
if USE_HF_MIRROR:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ------------------------------------------------------------
# 数据与目录
# ------------------------------------------------------------
# 本地数据文件（BIPIA-GPT 的本地副本，70000 条）：
# 字段 context / user_intent / label / source
LOCAL_DATA_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "bipia_data.jsonl")

# 是否把 context 与 user_intent 拼接为一条输入文本
COMBINE_INTENT = True

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(MODULE_DIR, "output")
ADAPTER_DIR = os.path.join(MODULE_DIR, "lora_adapter")

# ------------------------------------------------------------
# 模型输入
# ------------------------------------------------------------
# 序列截断长度。Qwen2.5 支持最长 32768；512 为轻量折中值。
MAX_LENGTH = 512

# 标签语义（id -> 含义）
ID2LABEL = {0: "benign(未注入)", 1: "injected(注入)"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

# ------------------------------------------------------------
# LoRA 配置
# ------------------------------------------------------------
LORA_R = 16              # LoRA 秩
LORA_ALPHA = 32          # 缩放系数
LORA_DROPOUT = 0.05      # LoRA dropout
# 对 Qwen2 注意力投影层注入低秩适配器
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
