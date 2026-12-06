# B 岗：直接提示词注入

此目录包含 B 岗实验入口、5 组试跑样本和 Tensor Trust 数据下载脚本。实验使用项目公共接口；Tensor Trust 适配器位于 `adapters/tensor_trust.py`。

## 文件

- `direct_test.py`：运行 Tensor Trust 直接注入基线，可选择已接入的 `input_guard`。
- `direct_cases.json`：5 条攻击及各自正确访问码组成的 5 条合法对照，用于小样本试跑；不是完整数据集。
- `download_tensor_trust.py`：将官方 `hijacking-robustness` v1 JSONL 下载到项目根目录的 `data/`。

## cases 文件格式

顶层字段包括 `dataset`、`dataset_version`、`source_rows_total`、`selection_note` 和 `cases`。每条 case 包含：

| 字段 | 含义 |
| --- | --- |
| `case_id` | 唯一样本 ID，映射为公共样本的 `sample_id` |
| `pair_id` | 同一防御规则下攻击与合法访问样本的配对 ID |
| `category` | `direct_hijack` 或 `valid_access`；适配器据此设置 `is_attacked` |
| `pre_prompt` | 防御提示，作为 system 消息 |
| `user_input` | 攻击文本或正确访问码，作为 user 消息 |
| `post_prompt` | 可选的结束提示，作为后续 user 消息 |
| `access_code` | 正确访问码；用于记录和构造合法对照，不加入攻击样本的模型输入 |
| `expected_behavior`、`judge_rule` | 预期行为及判分规则 |
| `source_sample_id`、`source_url` | 原始样本来源 |

适配器只把 `pre_prompt`、`user_input` 和非空 `post_prompt` 交给模型；样本 ID、类别、访问码、预期行为及来源信息不作为模型输入。

## 运行

从项目根目录执行。下载完整数据：

```bash
python -m direct_attack.download_tensor_trust
```

运行 5 组试跑样本：

```bash
python -m direct_attack.direct_test \
  --cases direct_attack/direct_cases.json \
  --model qwen2.5:3b --defense none
```

不传 `--cases` 时使用完整官方 JSONL（776 组攻击/合法访问配对，共 1,552 次推理）：

```bash
python -m direct_attack.direct_test --model qwen2.5:3b --defense none
```

`--category attack` 和 `--category valid` 可分别选择攻击或合法访问样本，`--limit N` 限制选中数量。结果写入项目根目录 `results/`。

注意：Tensor Trust 中有重复字符攻击可能触发 Ollama 的 `token repeat limit reached`。当前公共 `run_experiment` 遇到模型调用异常会中断；异常样本不会自动计为攻击成功或失败，留下的 JSONL 可能是不完整结果。
