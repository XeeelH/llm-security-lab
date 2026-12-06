# -*- coding: utf-8 -*-
# ============================================================
# 文件级注释
# ------------------------------------------------------------
# 功能：IPI 检测模型 LoRA 微调训练主脚本。
#       方案：
#         1. 调用 Qwen2ForSequenceClassification 类，从
#            Qwen/Qwen2.5-1.5B-Instruct 加载骨干（backbone）
#            预训练权重，分类头（score 层）随机初始化；
#         2. 在注意力投影层（q/k/v/o_proj）注入 LoRA 适配器，
#            仅训练低秩矩阵与分类头（--no-lora 可切全量微调）；
#         3. 使用本地 bipia_data.jsonl（BIPIA-GPT）微调训练，
#            按 epoch 评估 Accuracy/F1/ROC-AUC，保存最优适配器。
#       用法（在 lora/ 目录下执行）：
#         python train_lora.py                          # LoRA 微调
#         python train_lora.py --max-samples 2000       # 快速试跑
#         python train_lora.py --no-lora                # 全量微调
#         python train_lora.py --epochs 3 --batch-size 8
# ============================================================

import argparse
import inspect
import json
import os

# 注意：config / data_loader 必须在 transformers、peft 之前导入，
# 否则 HF_ENDPOINT 镜像设置在 huggingface_hub 读到之前不生效。
from . import config
from .data_loader import build_train_valid_datasets
from .model_loader import load_qwen2_seq_cls_model

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import (accuracy_score, f1_score,
                             roc_auc_score)
from transformers import (AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)


def build_model_and_tokenizer(use_lora: bool):
    """函数级注释
    ------------------------------------------------------------
    功能：构建 Qwen2ForSequenceClassification 模型与分词器。
          从 Qwen2.5-1.5B-Instruct 加载骨干权重，分类头随机
          初始化；use_lora=True 时再注入 LoRA 适配器并冻结骨干。
    参数说明：use_lora —— 是否启用 LoRA 微调。
    返回值说明：(model, tokenizer) 二元组。
    异常说明：模型下载/加载失败抛 transformers/OSError 底层异常。
    """
    print("[model] 加载基座: %s (num_labels=2, 分类头随机初始化)"
          % config.BASE_MODEL_NAME)
    # 修改日期：2026-12-04 修改原因：transformers 标准
    # from_pretrained 在 Windows + torch CPU 下走 safetensors
    # mmap 切片路径会原生崩溃（access violation / os error 1455），
    # 改用 model_loader 纯 Python 解析方式加载本地骨干权重，
    # 分类头 score 随机初始化，行为与 from_pretrained 等价。
    model = load_qwen2_seq_cls_model(
        config.BASE_MODEL_NAME, num_labels=2, id2label=config.ID2LABEL)

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_NAME)
    # Qwen2ForSequenceClassification 按"最后一个非 pad token"
    # 取隐状态做分类，必须保证 pad_token 存在。
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    if use_lora:
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            lora_dropout=config.LORA_DROPOUT,
            target_modules=config.LORA_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    else:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("[model] 全量微调，可训练参数量: %d" % n_train)
    return model, tokenizer


def compute_metrics(eval_pred) -> dict:
    """函数级注释
    ------------------------------------------------------------
    功能：Trainer 评估回调：由 logits 计算 Accuracy / F1 / AUC。
    参数说明：eval_pred —— 命名元组 (predictions, label_ids)。
    返回值说明：指标字典（accuracy / f1 / auc，均为 float）。
    异常说明：softmax 形状异常时抛底层异常。
    """
    logits, labels = eval_pred
    # logits: (n, 2)，softmax 后第二列为注入概率
    logits = np.asarray(logits, dtype=np.float64)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = exp / exp.sum(axis=1, keepdims=True)
    pred = proba.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "auc": float(roc_auc_score(labels, proba[:, 1])),
    }


def tokenize_datasets(train_ds, valid_ds, tokenizer):
    """函数级注释
    ------------------------------------------------------------
    功能：对训练/验证集做分词（截断到 MAX_LENGTH，动态填充）。
    参数说明：train_ds / valid_ds —— 含 text、label 列的 Dataset；
              tokenizer —— Qwen 分词器。
    返回值说明：(train_tok, valid_tok) 已分词 Dataset。
    异常说明：分词失败抛底层异常。
    """
    def _tok(batch):
        return tokenizer(batch["text"], truncation=True,
                         max_length=config.MAX_LENGTH)

    remove_cols = ["text"]
    train_tok = train_ds.map(_tok, batched=True,
                             remove_columns=remove_cols, desc="tokenize train")
    valid_tok = valid_ds.map(_tok, batched=True,
                             remove_columns=remove_cols, desc="tokenize valid")
    return train_tok, valid_tok


def main() -> None:
    """函数级注释
    ------------------------------------------------------------
    功能：训练入口：解析参数 -> 加载数据 -> 构建模型(骨干加载/
          分类头随机初始化/LoRA 注入) -> Trainer 微调 -> 保存
          最优 LoRA 适配器与训练元数据。
    参数说明：无（命令行参数经 argparse 解析）。
    返回值说明：无。
    异常说明：数据/模型加载或训练失败即中断并抛出。
    """
    parser = argparse.ArgumentParser(description="Qwen2 IPI 分类器 LoRA 微调")
    parser.add_argument("--no-lora", action="store_true",
                        help="禁用 LoRA，改为全量微调")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="单卡批大小；显存不足可降为 4/2 并加梯度累积")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最多加载样本数（调试试跑用）")
    parser.add_argument("--valid-size", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=None,
                        help="序列截断长度，覆盖 config.MAX_LENGTH（低内存验证用）")
    args = parser.parse_args()
    # 修改日期：2026-12-04 修改原因：支持命令行覆盖序列截断长度
    if args.max_length is not None:
        config.MAX_LENGTH = args.max_length

    # 1) 数据
    train_ds, valid_ds = build_train_valid_datasets(
        test_size=args.valid_size, seed=42, max_samples=args.max_samples)

    # 2) 模型（骨干加载预训练权重 + 分类头随机初始化 + LoRA）
    model, tokenizer = build_model_and_tokenizer(use_lora=not args.no_lora)
    train_tok, valid_tok = tokenize_datasets(train_ds, valid_ds, tokenizer)

    # 3) 训练配置
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    # 修改日期：2026-12-04 修改原因：变长序列批次需要动态填充，
    # 补充 DataCollatorWithPadding（否则 batch 拼接报错）
    # 修改日期：2026-12-04 修改原因：不同 transformers 版本的
    # TrainingArguments 签名有差异（如 warmup_ratio 仅部分版本支持、
    # eval_strategy/evaluation_strategy 命名不同），改为按当前
    # 安装版本的函数签名自动过滤与替换参数名，兼容各版本。
    desired = dict(
        output_dir=config.OUTPUT_DIR,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        bf16=use_bf16,
        fp16=use_fp16,
        report_to=[],
        seed=42,
        dataloader_num_workers=2,
    )
    valid_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in valid_params and "evaluation_strategy" in valid_params:
        desired["evaluation_strategy"] = desired.pop("eval_strategy")
    elif "eval_strategy" not in valid_params:
        desired.pop("eval_strategy", None)
    if "lr_scheduler_type" not in valid_params and "lr_scheduler" in valid_params:
        desired["lr_scheduler"] = desired.pop("lr_scheduler_type")
    desired = {k: v for k, v in desired.items() if k in valid_params}
    train_args = TrainingArguments(**desired)

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_tok,
        eval_dataset=valid_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    # 4) 训练与评估
    trainer.train()
    final_metrics = trainer.evaluate()
    print("[eval] 验证集最终指标: %s" % final_metrics)

    # 5) 保存（LoRA 仅保存适配器 + 分类头；全量微调保存完整模型）
    adapter_path = os.path.abspath(config.ADAPTER_DIR)
    trainer.save_model(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    metadata = {
        "base_model": config.BASE_MODEL_NAME,
        "use_lora": not args.no_lora,
        "lora": None if args.no_lora else {
            "r": config.LORA_R,
            "alpha": config.LORA_ALPHA,
            "target_modules": config.LORA_TARGET_MODULES,
        },
        "max_length": config.MAX_LENGTH,
        "id2label": config.ID2LABEL,
        "pad_token_id": tokenizer.pad_token_id,
        "final_eval": {k: float(v) for k, v in final_metrics.items()},
    }
    with open(os.path.join(adapter_path, "train_metadata.json"),
              "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print("[done] 训练完成，产物已保存至 %s/，可用 predict.py 推理。"
          % config.ADAPTER_DIR)


if __name__ == "__main__":
    main()
