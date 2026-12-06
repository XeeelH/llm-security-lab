# -*- coding: utf-8 -*-
# ============================================================
# 文件级注释
# ------------------------------------------------------------
# 功能：Qwen2ForSequenceClassification 本地权重加载模块。
#       从本地模型目录加载骨干（backbone）预训练权重，分类头
#       （score 层，bias=False）随机初始化。
#       实现说明：transformers 标准路径 from_pretrained 在
#       Windows + torch CPU 环境下走 safetensors mmap 切片
#       （PySafeSlice -> UntypedStorage.__getitem__），存在原生
#       崩溃（access violation / os error 1455）问题；本模块用
#       纯 Python 解析 safetensors 文件格式（8 字节长度头 +
#       JSON 元数据 + 按偏移读取字节），完全绕开原生 mmap 代码，
#       以 meta 空壳模型 + assign=True 逐张量赋值，峰值内存最小。
# 作者：seahigh
# 版本：1.1.0
# 生成日期：2026-12-04
# 修改日期：2026-12-04
# 修改记录：
#   2026-12-04 初次生成（原因：修复 from_pretrained 原生崩溃，
#               改用本地权重离线加载）。
# ============================================================

import json
import os
import struct
from typing import Optional

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, Qwen2ForSequenceClassification

# safetensors dtype 字符串 -> torch dtype 映射
_DTYPES = {
    "F32": torch.float32, "F64": torch.float64,
    "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16,
    "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
}


def read_safetensors_manual(path: str) -> dict:
    """函数级注释
    ------------------------------------------------------------
    功能：纯 Python 解析单个 safetensors 文件并返回张量字典。
          不依赖 safetensors 原生库，避免 mmap 切片原生崩溃。
    参数说明：path —— safetensors 文件路径。
    返回值说明：{参数名: torch.Tensor} 字典（保持文件原 dtype）。
    异常说明：文件头解析失败抛 ValueError；IO 错误抛 OSError。
    """
    sd = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
        data_start = 8 + n
        for name, info in header.items():
            if name == "__metadata__":
                continue
            s, e = info["data_offsets"]
            f.seek(data_start + s)
            raw = f.read(e - s)
            t = torch.frombuffer(
                bytearray(raw), dtype=_DTYPES[info["dtype"]])
            sd[name] = t.reshape(info["shape"]).clone()
            del raw
    return sd


def load_qwen2_seq_cls_model(model_dir: str,
                             num_labels: int = 2,
                             id2label: Optional[dict] = None) -> Qwen2ForSequenceClassification:
    """函数级注释
    ------------------------------------------------------------
    功能：从本地目录加载 Qwen2ForSequenceClassification：
          1. 读取本地 config 构建模型骨架（meta 设备，0 内存）；
          2. 纯 Python 读取目录下全部 *.safetensors 分片权重；
          3. 分类头 score（Linear(hidden, num_labels, bias=False)）
             以 initializer_range 随机初始化，骨干加载预训练权重；
          4. load_state_dict(assign=True) 完成参数绑定。
    参数说明：
        model_dir : 本地模型目录（含 config.json 与 safetensors 权重）
        num_labels : 分类类别数（IPI 检测为 2）
        id2label   : 标签 id -> 名称映射，None 用 0/1
    返回值说明：已加载权重的 Qwen2ForSequenceClassification
                （CPU 上，保持权重原 dtype）。
    异常说明：目录或权重文件缺失抛 FileNotFoundError；
              权重与模型结构不匹配时 load_state_dict 结果中
              missing 含 backbone 参数名（调用方应校验）。
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError("本地模型目录不存在: %s" % model_dir)
    shard_files = sorted(
        os.path.join(model_dir, f) for f in os.listdir(model_dir)
        if f.endswith(".safetensors"))
    if not shard_files:
        raise FileNotFoundError("目录下未找到 safetensors 权重文件: %s" % model_dir)

    # 1) meta 空壳模型（不占内存）
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg.num_labels = num_labels
    cfg.id2label = id2label or {0: "benign(未注入)", 1: "injected(注入)"}
    cfg.label2id = {v: k for k, v in cfg.id2label.items()}
    with init_empty_weights():
        model = Qwen2ForSequenceClassification(cfg)

    # 2) 逐分片读取全部权重
    sd = {}
    weight_dtype = torch.bfloat16
    for path in shard_files:
        shard = read_safetensors_manual(path)
        sd.update(shard)
        first = next(iter(shard.values()))
        weight_dtype = first.dtype
    print("[loader] 已读取 %d 个权重分片, %d 个张量, dtype=%s"
          % (len(shard_files), len(sd), weight_dtype))

    # 3) 分类头随机初始化（Qwen2 score 层 bias=False，仅 weight）
    sd["score.weight"] = torch.randn(
        num_labels, cfg.hidden_size,
        dtype=weight_dtype) * cfg.initializer_range

    # 4) 绑定参数（assign=True 直接引用张量，无复制开销）
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    backbone_missing = [k for k in missing if not k.startswith("score")]
    if backbone_missing:
        raise RuntimeError("骨干权重缺失: %s ..." % backbone_missing[:5])
    del sd
    print("[loader] 骨干加载完成, 分类头 score 已随机初始化 "
          "(missing=%d, unexpected=%s)" % (len(missing), unexpected or "[]"))
    return model
