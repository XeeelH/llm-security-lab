# -*- coding: utf-8 -*-
# ============================================================
# 功能：IPI 检测流水线的数据加载模块。负责从 HuggingFace 加载
#       MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT 数据集，
#       自动探测文本列与标签列，并把标签统一归一化为 0/1
#       （0 = 未注入 / 良性，1 = 注入 / 恶意），最终输出
#       (texts, labels) 供 GTE 嵌入与树模型训练使用。
# ============================================================

import json
import os
from typing import List, Tuple

# config 须在 datasets 之前导入，确保 HF 镜像设置生效
from . import config

from datasets import load_dataset, get_dataset_config_names


def load_local_jsonl() -> Tuple[List[str], List[int], dict]:
    """函数级注释
    ------------------------------------------------------------
    功能：读取本地 bipia_data.jsonl（BIPIA-GPT 数据集的本地副本）。
          每行 JSON 含 context / user_intent / label / source 字段；
          文本按 config.COMBINE_INTENT 决定是否拼接 user_intent。
    参数说明：无。
    返回值说明：(texts, labels, col_info) 三元组。
    异常说明：本地文件不存在抛 FileNotFoundError；
              行 JSON 解析失败抛 ValueError（附行号）。
    """
    path = os.path.abspath(config.LOCAL_DATA_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError("本地数据文件不存在: %s" % path)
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


def _pick_column(column_names: List[str], candidates: List[str]) -> str:
    """函数级注释
    ------------------------------------------------------------
    功能：在数据集实际列名中按候选优先级挑选文本列/标签列。
    参数说明：
        column_names : 数据集实际存在的列名列表
        candidates   : 候选列名（按优先级排列）
    返回值说明：命中的列名；未命中返回 None。
    异常说明：不主动抛异常。
    """
    lower_map = {name.lower(): name for name in column_names}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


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


def load_dataset_texts_labels(text_col: str = None,
                              label_col: str = None) -> Tuple[List[str], List[int], dict]:
    """函数级注释
    ------------------------------------------------------------
    功能：加载 BIPIA-GPT 数据集并抽取出干净的 (texts, labels)。
          合并数据集所有 split（train/test 划分交由上层负责），
          自动探测文本列与标签列，过滤空样本。
    参数说明：
        text_col  : 手动指定文本列名；None 表示自动探测
        label_col : 手动指定标签列名；None 表示自动探测
    返回值说明：(texts, labels, col_info) 三元组，
        col_info 含 text_col / label_col / n_samples。
    异常说明：
        ValueError —— 未找到文本列/标签列，或标签非二值。
        datasets 库底层网络/解析异常会原样向上抛出。
    """
    # 修改日期：2026-12-04 修改原因：优先使用本地 bipia_data.jsonl，
    # 加载失败（文件缺失/解析异常）时回退 HuggingFace 在线加载。
    try:
        return load_local_jsonl()
    except FileNotFoundError as exc:
        print("[data] %s，回退 HuggingFace 在线加载。" % exc)

    print("[data] 正在加载数据集: %s ..." % config.DATASET_NAME)
    try:
        raw = load_dataset(config.DATASET_NAME)
    except ValueError as exc:
        # 数据集存在多配置（如按任务类型分 email/webpage 等）时，
        # 默认加载失败；此时取第一个配置。
        print("[data] 默认配置加载失败(%s)，尝试枚举数据集配置 ..." % exc)
        cfg_names = get_dataset_config_names(config.DATASET_NAME)
        print("[data] 可用配置: %s" % cfg_names)
        raw = load_dataset(config.DATASET_NAME, cfg_names[0])

    # 合并所有 split 的样本
    column_names = None
    rows = []
    for split in list(raw.keys()):
        ds = raw[split]
        if column_names is None:
            column_names = ds.column_names
        rows.extend(ds)

    if column_names is None:
        raise ValueError("数据集没有任何 split。")

    text_col = text_col or _pick_column(column_names, config.TEXT_COLUMN_CANDIDATES)
    label_col = label_col or _pick_column(column_names, config.LABEL_COLUMN_CANDIDATES)
    print("[data] 探测到文本列=%s, 标签列=%s, 全部列=%s"
          % (text_col, label_col, column_names))
    if text_col is None or label_col is None:
        raise ValueError("未能自动探测到文本列/标签列，"
                         "请用 --text-col/--label-col 手动指定。")

    texts, labels = [], []
    # 修改日期：2026-12-04 修改原因：在线加载路径同样支持
    # context+user_intent 组合文本，与本地加载逻辑保持一致。
    intent_col = _pick_column(column_names, config.INTENT_COLUMN_CANDIDATES)
    for row in rows:
        text_value = str(row[text_col] or "").strip()
        if config.COMBINE_INTENT and intent_col and intent_col != text_col:
            intent_value = str(row.get(intent_col) or "").strip()
            if intent_value:
                text_value = (text_value + "\n" + intent_value).strip()
        if not text_value:
            continue
        texts.append(text_value)
        labels.append(normalize_label(row[label_col]))

    col_info = {
        "text_col": text_col,
        "label_col": label_col,
        "n_samples": len(texts),
        "n_injected": int(sum(labels)),
        "n_benign": len(labels) - int(sum(labels)),
    }
    print("[data] 有效样本 %d 条，注入 %d 条，良性 %d 条"
          % (col_info["n_samples"], col_info["n_injected"], col_info["n_benign"]))
    return texts, labels, col_info
