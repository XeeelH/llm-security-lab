# -*- coding: utf-8 -*-
# ============================================================
# 文件级注释
# ------------------------------------------------------------
# 功能：IPI 检测流水线的 GTE 嵌入模块。把外部内容文本编码为
#       稠密向量（L2 归一化），并提供 .npz 嵌入缓存读写，
#       避免重复编码带来的重复开销。
#       流水线位置：外部内容 -> GTE -> 稠密向量。
# 作者：seahigh
# 版本：1.0.0
# 生成日期：2026-12-04
# 修改日期：2026-12-04
# 修改记录：
#   2026-12-04 初次生成（原因：搭建 GTE 嵌入环节）。
# ============================================================

import hashlib
from typing import List

# config 须在 torch/transformers 之前导入，确保 HF 镜像设置生效
from . import config

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class GTEEmbedder:
    """类级注释
    ------------------------------------------------------------
    功能：基于 GTE 模型把文本批量编码为归一化稠密向量。
    成员说明：
        model_name : GTE 模型名称（HuggingFace ID）
        device     : 运行设备（cuda 优先，无则 cpu）
        tokenizer  : 分词器
        model      : Transformer 编码器
    异常说明：
        模型下载/加载失败时抛 transformers/OSError 等底层异常；
        encode() 输入为空列表时抛 ValueError。
    """

    def __init__(self, model_name: str = None):
        """函数级注释
        ------------------------------------------------------------
        功能：初始化并加载 GTE 模型与分词器。
        参数说明：model_name —— GTE 模型名，缺省用 config 中默认值。
        返回值说明：无。
        异常说明：模型/分词器下载或加载失败时抛底层异常。
        """
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("[embed] 加载 GTE 模型 %s (device=%s) ..."
              % (self.model_name, self.device))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(
            self.model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str],
              batch_size: int = None,
              show_progress: bool = True) -> np.ndarray:
        """函数级注释
        ------------------------------------------------------------
        功能：批量编码文本 -> 稠密向量矩阵（行向量已 L2 归一化）。
              采用 attention mask 感知的 mean pooling。
        参数说明：
            texts          : 文本列表
            batch_size     : 批大小，缺省用 config.EMBED_BATCH_SIZE
            show_progress  : 是否打印进度
        返回值说明：np.ndarray，形状 (n_texts, embed_dim)。
        异常说明：texts 为空列表抛 ValueError；模型前向异常原样抛出。
        """
        if not texts:
            raise ValueError("encode() 输入文本列表为空。")
        batch_size = batch_size or config.EMBED_BATCH_SIZE
        all_vecs = []
        n = len(texts)
        for start in range(0, n, batch_size):
            batch = texts[start:start + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=config.EMBED_MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            hidden = outputs.last_hidden_state               # (b, L, d)
            mask = inputs["attention_mask"].unsqueeze(-1)     # (b, L, 1)
            summed = (hidden * mask).sum(dim=1)                # (b, d)
            counts = mask.sum(dim=1).clamp(min=1)              # (b, 1)
            vecs = summed / counts
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
            all_vecs.append(vecs.cpu().numpy())
            if show_progress:
                done = min(start + batch_size, n)
                print("\r[embed] 进度 %d/%d" % (done, n), end="", flush=True)
        if show_progress:
            print()
        return np.vstack(all_vecs)

    @property
    def dim(self) -> int:
        """函数级注释
        ------------------------------------------------------------
        功能：获取嵌入维度（编码器 hidden_size）。
        参数说明：无。
        返回值说明：int，嵌入向量维度。
        异常说明：不抛异常。
        """
        return self.model.config.hidden_size


# ------------------------------------------------------------
# 嵌入缓存（避免重复编码）
# ------------------------------------------------------------
def texts_sha1(texts: List[str]) -> str:
    """函数级注释
    ------------------------------------------------------------
    功能：计算文本列表的整体指纹（sha1），用于校验缓存有效性。
    参数说明：texts —— 文本列表。
    返回值说明：40 位十六进制指纹字符串。
    异常说明：不抛异常。
    """
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def save_embedding_cache(path: str, embeddings: np.ndarray, texts: List[str]) -> None:
    """函数级注释
    ------------------------------------------------------------
    功能：把嵌入矩阵与文本指纹一起写入 .npz 缓存文件。
    参数说明：
        path       : 缓存文件路径（.npz）
        embeddings : 嵌入矩阵 (n, d)
        texts      : 生成该矩阵的文本列表（仅存指纹）
    返回值说明：无。
    异常说明：磁盘写入失败时抛 OSError。
    """
    np.savez_compressed(
        path,
        embeddings=embeddings.astype(np.float32),
        sha1=np.array(texts_sha1(texts)),
    )
    print("[cache] 嵌入缓存已保存: %s" % path)


def load_embedding_cache(path: str, texts: List[str]) -> np.ndarray:
    """函数级注释
    ------------------------------------------------------------
    功能：读取嵌入缓存；文本指纹不一致时视为无效返回 None。
    参数说明：
        path  : 缓存文件路径
        texts : 当前文本列表（用于指纹比对）
    返回值说明：命中且指纹一致返回嵌入矩阵，否则返回 None。
    异常说明：不主动抛异常（文件缺失视为缓存未命中）。
    """
    import os
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=False)
    if str(data["sha1"]) != texts_sha1(texts):
        print("[cache] 缓存指纹不匹配，将重新编码。")
        return None
    return data["embeddings"]
