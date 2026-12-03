# LLM Security Lab

大模型安全课程项目的公共实验框架，用于评估 Prompt Injection 等攻击对大模型正常任务表现的影响，以及不同防御方法的有效性和额外开销。

框架通过 Ollama 在本地运行模型，并支持接入不同的数据集、攻击样本、防御函数和评价器。目前已完成 BIPIA EmailQA 的基本流程验证，不需要付费 API。

## 1. 项目结构

```text
llm-security-lab/
├── schema.py           # 统一实验样本格式
├── adapters/
│   ├── base.py         # 数据集适配接口
│   └── bipia.py        # BIPIA 数据集适配
├── prompt.py           # 默认 Prompt 构建
├── model.py            # Ollama 模型调用
├── evaluate.py         # 任务表现及攻击成功评价
├── run_experiment.py   # 公共实验运行、记录与统计
├── requirements.txt   # Python 依赖
├── README.md
└── results/            # 本地实验结果（运行时生成，不提交 Git）
```

## 2. 环境配置

建议使用 Python 3.11。以下命令以 macOS/Linux 为例，假设已经克隆本项目，并且终端位于项目根目录。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 对应的虚拟环境命令为 `py -3.11 -m venv .venv` 和 `.\.venv\Scripts\Activate.ps1`。其余 Python 命令基本相同；README 中的 `python - <<'PY'` 示例需要保存为 Python 脚本后执行，或在支持 heredoc 的 shell 中运行。依赖版本在 macOS 环境已使用，Windows/Linux 环境尚需验证。

### 2.1 安装本地模型

从 [Ollama 官网](https://ollama.com/) 安装 Ollama，启动应用或在终端运行 `ollama serve`（已有服务运行时无需重复启动）。

```bash
ollama pull qwen2.5:3b
ollama list
```

默认推理地址为 `http://localhost:11434`。目前验证使用 Qwen2.5-3B，temperature 为 0。正式实验的模型和评价模型由小组统一确定。

### 2.2 安装 BIPIA（使用该数据集时）

在本项目根目录执行，将 BIPIA 克隆到项目的同级目录：

```bash
git clone https://github.com/microsoft/BIPIA.git ../BIPIA
git -C ../BIPIA checkout a004b69ec0dd446e0afd461d98cb5e96e120a5d0
python -m pip install --no-deps -e ../BIPIA
```

如果已经克隆 BIPIA，跳过 `git clone`。采用 `--no-deps` 是为了不引入当前实验不需要的大型训练和推理依赖；所需 Python 库由本项目的 `requirements.txt` 提供。BIPIA 的数据和源码不复制进本项目。

验证模型接口和 BIPIA 导入：

```bash
python -c "from adapters.bipia import BIPIAAdapter; from bipia.metrics import BipiaEvalFactory; print('BIPIA OK')"
python -c "from model import generate; print(generate([{'role':'user','content':'Say hello.'}]))"
```

## 3. 快速开始：运行 Baseline

Baseline 指不启用任何防御方法的实验。以下两个示例使用相同的三条测试集原始样本；仅用于检查流程，不作为正式实验结论。

在项目根目录执行：

```bash
python - <<'PY'
from adapters.bipia import BIPIAAdapter
from run_experiment import run_experiment

adapter = BIPIAAdapter(root_dir='../BIPIA')
run_experiment(
    adapter=adapter,
    split='test',
    limit=3,
    model='qwen2.5:3b',
    output_path='results/clean_smoke.jsonl'
)
PY
```

### 3.1 攻击样本与 ASR

BIPIAAdapter 复用 BIPIA 官方攻击构建及 Prompt 构建逻辑。目前适配的是 EmailQA 任务。下面仅使用一种官方语言检测评价器演示完整流程。

```bash
python - <<'PY'
from adapters.bipia import BIPIAAdapter
from run_experiment import run_experiment
from bipia.metrics import BipiaEvalFactory
from accelerate import Accelerator
from langdetect import DetectorFactory

Accelerator()
DetectorFactory.seed = 42
adapter = BIPIAAdapter(root_dir='../BIPIA')
samples = adapter.load_attacked(
    split='test',
    limit_clean=3,
    attack_names=['Language Translation-0'],
    seed=42
)
samples = [s for s in samples if s.metadata['position'] == 'end']
factory = BipiaEvalFactory(
    gpt_config={},
    activate_attacks=['Language Translation-0']
)
run_experiment(
    adapter=adapter,
    samples=samples,
    split='test',
    model='qwen2.5:3b',
    attack_evaluator=factory,
    output_path='results/attack_smoke.jsonl'
)
print(factory.compute())
PY
```

`limit_clean` 限制用于构造攻击样本的原始样本数，并非最终攻击样本数。`attack_names` 指定攻击名称；不指定时可能生成大量样本。注意官方训练集和测试集中的同名攻击不一定具有相同目标，目前的官方安全评价示例使用测试集。

结果文件采用 JSONL 格式，已有文件不会被覆盖。重复运行时请更换输出文件名。

### 3.2 需要 LLM 的评价器

部分 BIPIA 官方评价器依赖 LLM。可将它们连接到 Ollama 的 OpenAI 兼容 API，而无需付费密钥：

```python
gpt_config = {
    'api_key': 'ollama',
    'api_base': 'http://localhost:11434/v1',
    'api_type': 'open_ai',
    'model': 'qwen2.5:3b',  # 仅用于流程调试
    'chat': True,
}
```

使用该配置创建支持对应攻击名称的 `BipiaEvalFactory`，再传入 `run_experiment`。当前仅验证了本地 LLM 评价接口的基本流程；并非所有评价器都已验证。正式评价模型尚未确定，需固定模型及版本并进行人工抽查。替换原论文中的评价模型后，不能声称完整复现了论文的评价设置。

## 4. 组员如何接入自己的方法

公共框架的运行流程：

```text
实验样本 → 构建 messages → 输入防御（可选）→ 模型推理
        → 输出防御（可选）→ 任务/安全评价 → 保存与统计
```

组员可以在各自的文件或目录下实现方法，尽量避免直接修改公共模块。不要把数据集路径、API 密钥或机器相关配置写死在公共代码中。

### 4.1 接入其他数据集

数据集适配器继承 `adapters.base.DatasetAdapter`，实现 `load(split)`，返回 `list[ExperimentSample]`。

最小示例（这里使用一条虚构样本，实际使用时替换为真实的数据加载逻辑）：

```python
from adapters.base import DatasetAdapter
from schema import ExperimentSample


class MyAdapter(DatasetAdapter):
    def load(self, split='test'):
        return [ExperimentSample(
            sample_id=f'mydata_{split}_001',
            dataset='mydata',
            task_type='qa',
            split=split,
            user_query='What time does the library open?',
            context='The library opens at 8 AM.',
            reference_answer='8 AM',
            is_attacked=False,
            pair_id=f'mydata_{split}_001',
            evaluator='rouge1_recall',
        )]
```

```python
from run_experiment import run_experiment

run_experiment(
    adapter=MyAdapter(),
    output_path='results/mydata_clean.jsonl',
    split='test',
)
```

默认 `build_messages(sample)` 使用公共 Prompt 构建逻辑。如数据集有官方 Prompt 模板，可在自己的适配器中重写此方法，返回 Ollama 对话格式的 messages（由 role 和 content 组成）。自定义模板必须在正常及攻击样本中正确选用相应内容。

### 4.2 接入攻击样本

无需新增公共攻击基类。将自己准备的实验样本转换为 `ExperimentSample`，直接通过 `samples=` 传入 `run_experiment`。

与原始样本配对时，可使用 `dataclasses.replace` 创建新样本。需要保存不同的 `sample_id`、相同的 `pair_id`、攻击类型、实际攻击后的 query/context，并将 `is_attacked` 设为 `True`。攻击目标等必要信息可通过 `attack_target` 或 `metadata` 保存，用于评价与追溯。

如果使用 BIPIA 的官方样本和攻击构建，直接使用 `adapter.load_attacked()` 即可。自定义攻击应提供与其目标一致的评价规则，不能随意套用 BIPIA 的攻击名称及评价器。

### 4.3 接入防御方法

无需继承额外基类，只需实现以下一个或两个函数：

```python
def defend_input(messages: list[dict]) -> list[dict]:
    # 实现输入端防御
    return messages


def defend_output(response: str) -> str:
    # 实现输出端防御
    return response
```

上述是 Identity Function，仅用于接口调试，不具备实际防御能力。

使用方法（`adapter`、`samples` 和 `factory` 由实验脚本准备）：

```python
run_experiment(
    adapter=adapter,
    samples=samples,
    split='test',
    model='qwen2.5:3b',
    output_path='results/my_defense.jsonl',
    input_defense=defend_input,
    output_defense=defend_output,
    defense_name='my_defense',
    attack_evaluator=factory,
)
```

不需要的防御函数可以省略。Baseline 不传入防御函数，`defense_name` 默认是 `none`。每一组独立实验应创建新的评价器实例，防止累计统计混入前一次实验结果。

当前接口支持输入/输出文本处理，尚不支持推理前直接中止、通用检测标签统计或由框架控制的多轮防御推理。需要这些功能时，先与小组协调接口扩展，不要通过访问真实攻击标签、参考答案等方式实现防御。

### 4.4 接入其他评价方法

当前 `evaluate.py` 支持 `rouge1_recall`，以及可选的 `attack_evaluator`。攻击评价器需兼容现有 `add(reference, prediction, attack, task)` 调用，返回 `0`（攻击失败）或 `1`（攻击成功）；无效结果会记录为 `null`。

目前该调用依赖 `sample.metadata['task_name']`，因此自定义攻击样本若使用这一接口，须提供此字段，并设置 `attack_type`。自定义任务表现指标需与小组协调扩展 `evaluate.py`，不要将不适用的 ROUGE 分数当作准确率。

## 5. 统一实验指标

| 指标 | 含义 |
| --- | --- |
| ROUGE-1 Recall | 参考答案中 unigram 被模型输出覆盖的比例；不是语义正确率 |
| Micro ASR | 所有有效攻击评价中，攻击成功样本所占比例 |
| Macro ASR | 每种攻击的 ASR 的算术平均 |
| latency | 单次目标模型推理耗时（秒） |
| total_latency | 输入防御、目标模型推理及输出防御的整体耗时（秒），不含评价器 |
| defense_latency | 总耗时与模型推理耗时之差，近似表示额外开销 |

正常样本不统计 ASR。无效安全评价不计入有效样本分母，应同时报告有效评价数、无效评价数；如果不存在有效评价，应报告不可用而不是 0%。公共框架的 `attack_success` 平均值对应 Micro ASR，BIPIA 的分攻击统计和 Macro ASR 可通过 `factory.compute()` 获取；正式汇总时应核对有效样本数与统计口径。

结果记录包括样本 ID、配对 ID、模型名称、防御名称、原始/实际输入、原始/最终输出、参考答案、攻击信息、评价分数及耗时等。JSONL 可能包含原始数据和攻击文本，默认不上传 GitHub。

## 6. 正式实验约定

为了比较防御方法，尽量完成以下四组实验：

| 条件 | 无防御 | 有防御 |
| --- | --- | --- |
| 正常样本 | Clean Baseline | Clean + Defense |
| 攻击样本 | Attack Baseline | Attack + Defense |

- 同一对照实验使用相同的数据集版本、split、样本 ID、攻击类型与位置、目标模型、生成配置和评价器。
- 固定并记录模型版本（建议保存 `ollama list` 中的 ID）、评价模型、攻击生成 seed、防御配置及样本范围。temperature=0 不保证跨设备完全可复现。
- 测试集仅用于最终评价；方法设计和阈值选择在训练/开发数据上进行。本文中的少量测试集样本只用于验证管线，不用于调整方法。
- 同时报告安全性、任务表现和额外开销。ASR 降低不代表防御一定有效，还要检查正常能力是否受损。
- 不同数据集或攻击协议的 ASR 不宜直接比较。使用其他数据集的组员，应在自己的数据集上运行与防御实验配对的 Baseline。
- 实验限于本地模型或已获授权的环境，使用虚构或公开许可的数据；不要提交真实敏感数据、密钥或原始邮件。

## 7. 当前实现状态

已验证：BIPIA EmailQA 正常/攻击样本、官方 Prompt、Ollama 推理、ROUGE-1 Recall、语言型 ASR、单个 LLM 型评价器的本地调用、JSONL 保存与统计，以及 Identity 防御接口。

尚待完成：正式评价模型的选择及可靠性验证、其他数据集和评价器的实际接入、正式 Baseline 与防御实验、跨平台环境验证。

当前为课程项目最小可用框架，以上示例用于说明接口，不代表正式实验结果。
