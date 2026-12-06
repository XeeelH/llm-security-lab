# -*- coding: utf-8 -*-
# ============================================================
# 功能：IPI 检测分类器的训练主脚本。
#       完整流水线：
#         外部内容 -> GTE -> 稠密向量 -> XGBoost/LightGBM
#         -> 注入概率 / 二分类标签
#       训练两个树模型、在留出测试集上评估（Accuracy/Precision/
#       Recall/F1/ROC-AUC）、保存模型与元数据到 artifacts/ 目录。
#       用法（在 embedding/ 目录下执行）：
#         python train.py                      # 同时训练 XGB + LGBM
#         python train.py --model lgbm         # 只训练 LightGBM
#         python train.py --text-col xxx --label-col yyy
#         python train.py --no-cache           # 强制重新编码
# ============================================================

import argparse
import json
import os
from typing import List, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score,
                              precision_score, recall_score,
                              roc_auc_score)
from sklearn.model_selection import train_test_split

from . import config
from .data_loader import load_dataset_texts_labels
from .embedder import (
    GTEEmbedder,
    load_embedding_cache,
    save_embedding_cache,
)


def embed_with_cache(embedder: GTEEmbedder, texts: List[str],
                     split_tag: str, use_cache: bool = True) -> np.ndarray:
    """函数级注释
    ------------------------------------------------------------
    功能：带缓存地编码文本（train/test 各自一份 .npz 缓存）。
    参数说明：
        embedder : GTE 嵌入器实例
        texts    : 文本列表
        split_tag: 分片标记（train / test），用于缓存命名
        use_cache: 是否允许读写缓存
    返回值说明：嵌入矩阵 np.ndarray (n, d)。
    异常说明：编码失败时抛底层异常。
    """
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    model_short = config.EMBEDDING_MODEL_NAME.split("/")[-1]
    cache_path = os.path.join(
        config.CACHE_DIR, "%s_%s.npz" % (model_short, split_tag))

    if use_cache:
        cached = load_embedding_cache(cache_path, texts)
        if cached is not None:
            print("[embed] 命中缓存: %s" % cache_path)
            return cached

    embeddings = embedder.encode(texts)
    save_embedding_cache(cache_path, embeddings, texts)
    return embeddings


def train_xgb(X: np.ndarray, y: np.ndarray, cfg: config.TrainConfig) -> xgb.XGBClassifier:
    """函数级注释
    ------------------------------------------------------------
    功能：在嵌入特征上训练 XGBoost 二分类器。
    参数说明：X —— 训练嵌入矩阵；y —— 0/1 标签；cfg —— 训练配置。
    返回值说明：已拟合的 xgb.XGBClassifier。
    异常说明：训练失败抛 xgboost 底层异常。
    """
    print("[train] 训练 XGBoost ...")
    model = xgb.XGBClassifier(**cfg.xgb_params)
    model.fit(X, y)
    return model


def train_lgbm(X: np.ndarray, y: np.ndarray, cfg: config.TrainConfig) -> lgb.LGBMClassifier:
    """函数级注释
    ------------------------------------------------------------
    功能：在嵌入特征上训练 LightGBM 二分类器。
    参数说明：X —— 训练嵌入矩阵；y —— 0/1 标签；cfg —— 训练配置。
    返回值说明：已拟合的 lgb.LGBMClassifier。
    异常说明：训练失败抛 lightgbm 底层异常。
    """
    print("[train] 训练 LightGBM ...")
    model = lgb.LGBMClassifier(**cfg.lgbm_params)
    model.fit(X, y)
    return model


def evaluate(name: str, model, X_te: np.ndarray, y_te: np.ndarray,
              threshold: float) -> dict:
    """函数级注释
    ------------------------------------------------------------
    功能：在测试集上评估模型，输出指标与混淆矩阵。
    参数说明：
        name     : 模型显示名（xgboost / lightgbm）
        model    : 已拟合模型（sklearn API）
        X_te     : 测试嵌入矩阵
        y_te     : 测试标签
        threshold: 概率 -> 标签阈值
    返回值说明：指标字典（含 accuracy/precision/recall/f1/auc、
                混淆矩阵、预测概率示例）。
    异常说明：predict_proba 失败抛底层异常。
    """
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y_te, proba)), 4),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    print("\n===== %s 测试集评估 =====" % name.upper())
    for k in ("accuracy", "precision", "recall", "f1", "auc"):
        print("  %-10s: %.4f" % (k, metrics[k]))
    print("  混淆矩阵(行=真实0/1, 列=预测0/1): %s" % metrics["confusion_matrix"])
    print(classification_report(
        y_te, pred, target_names=["benign(未注入)", "injected(注入)"],
        zero_division=0))
    return metrics


def save_artifacts(models: dict, metrics_list: List[dict],
                   col_info: dict, embed_dim: int,
                   cfg: config.TrainConfig) -> dict:
    """函数级注释
    ------------------------------------------------------------
    功能：把训练好的模型、评估指标、推理所需元数据保存到
          artifacts/ 目录，并返回元数据字典。
    参数说明：
        models       : {模型名: 已拟合模型}
        metrics_list : 各模型评估指标列表
        col_info     : 数据集列信息
        embed_dim    : 嵌入维度
        cfg          : 训练配置
    返回值说明：metadata 字典（predict.py 据此重建推理环境）。
    异常说明：写盘失败抛 OSError。
    """
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)

    model_paths = {}
    if "xgboost" in models:
        path = os.path.join(config.ARTIFACTS_DIR, "xgb_model.json")
        models["xgboost"].save_model(path)
        model_paths["xgboost"] = os.path.basename(path)
    if "lightgbm" in models:
        path = os.path.join(config.ARTIFACTS_DIR, "lgbm_model.txt")
        models["lightgbm"].booster_.save_model(path)
        model_paths["lightgbm"] = os.path.basename(path)

    best = max(metrics_list, key=lambda m: m["f1"])
    metadata = {
        "dataset": config.DATASET_NAME,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "embedding_dim": int(embed_dim),
        "embedding_max_length": config.EMBED_MAX_LENGTH,
        "text_col": col_info["text_col"],
        "label_col": col_info["label_col"],
        "threshold": cfg.threshold,
        "best_model": best["model"],
        "model_paths": model_paths,
        "label_names": {"0": "benign(未注入)", "1": "injected(注入)"},
    }
    with open(os.path.join(config.ARTIFACTS_DIR, "metadata.json"),
              "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    with open(os.path.join(config.ARTIFACTS_DIR, "metrics.json"),
              "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "metrics": metrics_list},
                  f, ensure_ascii=False, indent=2)
    print("[save] 模型与元数据已保存至 %s/" % config.ARTIFACTS_DIR)
    return metadata


def main() -> None:
    """函数级注释
    ------------------------------------------------------------
    功能：训练流水线入口：加载参数 -> 加载数据 -> 划分 ->
          GTE 嵌入(带缓存) -> 训练 XGBoost/LightGBM -> 评估 -> 存档。
    参数说明：无（命令行参数经 argparse 解析）。
    返回值说明：无。
    异常说明：数据加载/嵌入/训练任一环节失败即中断并抛出。
    """
    parser = argparse.ArgumentParser(description="训练 IPI 轻量级检测分类器")
    parser.add_argument("--model", choices=["xgb", "lgbm", "both"], default="both",
                        help="训练哪个树模型：xgb / lgbm / both")
    parser.add_argument("--text-col", default=None, help="手动指定文本列名")
    parser.add_argument("--label-col", default=None, help="手动指定标签列名")
    parser.add_argument("--no-cache", action="store_true", help="禁用嵌入缓存")
    parser.add_argument("--test-size", type=float, default=None, help="测试集比例")
    args = parser.parse_args()

    cfg = config.TrainConfig()
    if args.test_size is not None:
        cfg.test_size = args.test_size

    # 1) 数据
    texts, labels, col_info = load_dataset_texts_labels(
        text_col=args.text_col, label_col=args.label_col)
    y = np.asarray(labels, dtype=int)

    # 2) 划分
    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, y, test_size=cfg.test_size,
        random_state=cfg.random_state, stratify=y)
    print("[split] 训练 %d 条 / 测试 %d 条" % (len(X_train_texts), len(X_test_texts)))

    # 3) GTE 嵌入（带缓存）
    embedder = GTEEmbedder()
    X_train = embed_with_cache(embedder, X_train_texts, "train",
                               use_cache=not args.no_cache)
    X_test = embed_with_cache(embedder, X_test_texts, "test",
                              use_cache=not args.no_cache)
    print("[embed] 嵌入维度: %d" % X_train.shape[1])

    # 4) 训练
    models, metrics_list = {}, []
    if args.model in ("xgb", "both"):
        models["xgboost"] = train_xgb(X_train, y_train, cfg)
        metrics_list.append(evaluate("xgboost", models["xgboost"],
                                     X_test, y_test, cfg.threshold))
    if args.model in ("lgbm", "both"):
        models["lightgbm"] = train_lgbm(X_train, y_train, cfg)
        metrics_list.append(evaluate("lightgbm", models["lightgbm"],
                                     X_test, y_test, cfg.threshold))

    # 5) 存档
    metadata = save_artifacts(models, metrics_list, col_info,
                              X_train.shape[1], cfg)
    best = metadata["best_model"]
    print("[done] 训练完成，最佳模型(F1): %s，位于 artifacts/，"
          "可用 predict.py 进行推理。" % best)


if __name__ == "__main__":
    main()
