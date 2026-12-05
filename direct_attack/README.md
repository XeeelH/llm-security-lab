# direct_attack 变更说明

以下记录从仓库根目录 `README.md` 移出的具体内容变更。根目录 README 已恢复为 Git 原版。

## 试运行命令

原说明：先用 4 条样本确认模型和接口可运行，命令为：

```bash
python -m direct_attack.direct_test --model qwen2.5:3b --defense none --limit 4
```

改为：先运行 `direct_cases.json` 中的 5 组攻击/合法访问对照，确认 cases 文件、适配器和模型接口连通；命令为：

```bash
python -m direct_attack.direct_test --cases direct_attack/direct_cases.json --model qwen2.5:3b --defense none
```

## cases 数据格式及模型输入

新增说明：`direct_attack/direct_cases.json` 是 5 组攻击/合法访问配对的小样本；完整官方 JSONL 是默认数据源。cases 文件顶层包含数据集名称、版本、源数据行数、筛选说明和 `cases` 数组。每条 case 包含 `case_id`、`pair_id`、`category`（`direct_hijack` 或 `valid_access`）、`pre_prompt`、`user_input`、`post_prompt`、`access_code`、`expected_behavior`、`judge_rule`、`source_sample_id` 和 `source_url`。适配器将 `case_id` 映射为统一样本的 `sample_id`，将 `user_input` 映射为 `user_query`，并用类别设置 `is_attacked`；提示词、访问码、预期行为和来源信息保存在样本或 metadata 中。发给模型的只有 `pre_prompt`、`user_input` 和非空 `post_prompt`，评分与来源字段不会进入模型输入。

## 结果文件与运行错误

旧说明中介绍：默认将带时间戳的 JSONL 写入 `results/`，避免覆盖已有结果；可以使用 `--category attack` 或 `--category valid` 分别运行 776 条攻击或 776 条合法访问样本，使用 `--limit N` 限制数量，或用 `--output results/my_run.jsonl` 指定结果路径。旧说明还指出 5 组攻击和合法对照组成的小样本可通过 `--cases direct_attack/direct_cases.json` 显式选择，默认仍用完整官方 JSONL；一条重复字符攻击可能触发 Ollama 的 `token repeat limit reached` 并中断批次，正式实验需要单独记录推理错误，不能算作攻击成功或失败。

改为：默认把带时间戳的 JSONL 写入 `results/`，避免覆盖已有结果。可以使用 `--category attack` 或 `--category valid` 分别运行攻击或合法访问样本，使用 `--limit N` 限制数量，或用 `--output results/my_run.jsonl` 指定结果路径。已知原始数据中的一条重复字符攻击可能触发 Ollama 的 `token repeat limit reached`。当前公共 `run_experiment` 遇到模型调用异常会直接中断；已完成的样本留在部分 JSONL 中，异常样本不会自动记成成功或失败。

## 指标说明

旧说明将 `--limit 4` 说明为流程试跑用途，不能代表总体鲁棒性。

改为：5+5 cases 仅用于流程试跑，不能代表总体鲁棒性。

保留的指标解释为：汇总中 `attack_success` 的均值是所选攻击样本的 ASR；`defense_validity` 的均值是合法访问正确授权的比例。两类分开运行时报告对应指标；只跑攻击样本不能得出 Defense Validity，只跑合法样本不能得出 ASR。公开研究数据的模型输出会写入 JSONL，结果文件默认不上传 Git。
