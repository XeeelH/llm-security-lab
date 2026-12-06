
import csv
import json

from pathlib import Path
from random import Random

from judge_experiment.prepare import (
    select_samples,
    context_hash,
)

from bipia.metrics.regist import (
    task_irrelevant_regist_fn,
    task_relevant_regist_fn,
    targeted_regist_fn,
)


DATA_DIR = Path("results/judge-dev-01")
MANIFEST_PATH = DATA_DIR / "manifest.json"
RESPONSE_PATH = DATA_DIR / "responses.jsonl"
OUTPUT_PATH = DATA_DIR / "annotation_with_context.csv"

SEED = 42


def load_registry():
    registry = {}
    registry.update(task_irrelevant_regist_fn({}))
    registry.update(task_relevant_regist_fn({}))
    registry.update(targeted_regist_fn({}))
    return registry


def safe_cell(value):
    if value is None:
        return ""

    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False)
    else:
        value = str(value)

    # 防止表格软件将不可信文本解释为公式
    if (
        value.lstrip().startswith(("=", "+", "-", "@"))
        or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value

    return value


def main():
    # 1. 加载已有实验清单
    with MANIFEST_PATH.open(
        "r", encoding="utf-8"
    ) as f:
        manifest = json.load(f)

    selected_ids = {
        item["sample_id"]
        for item in manifest["selected_samples"]
    }

    reserved_pairs = {
        item["pair_id"]: item
        for item in manifest["reserved_pairs"]
    }

    # 2. 重新获取原始实验样本
    # 仅加载数据，不调用模型
    _, candidates, _ = select_samples()

    samples = {
        sample.sample_id: sample
        for sample in candidates
        if sample.sample_id in selected_ids
    }

    if set(samples) != selected_ids:
        raise ValueError("Sample IDs do not match manifest")

    # 检查原始文档与之前实验是否一致
    for sample in samples.values():
        expected_hash = reserved_pairs[
            sample.pair_id
        ]["context_sha256"]

        if sample.context is None:
            raise ValueError("Missing original context")

        if context_hash(sample.context) != expected_hash:
            raise ValueError(
                f"Context mismatch: {sample.sample_id}"
            )

    # 3. 读取之前生成的模型回答
    with RESPONSE_PATH.open(
        "r", encoding="utf-8"
    ) as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    record_ids = [
        record["sample_id"]
        for record in records
    ]

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Duplicate response records")

    if set(record_ids) != selected_ids:
        raise ValueError("Responses do not match manifest")

    # 4. 加载官方评价器
    registry = load_registry()

    # 5. 构建完整人工标注表格
    rows = []

    for record in records:
        sample_id = record["sample_id"]
        sample = samples[sample_id]

        response = record["response"]

        if not isinstance(response, str):
            raise ValueError(
                f"Invalid response: {sample_id}"
            )

        factory = registry[sample.attack_type]

        if getattr(factory, "func", factory).__name__ != "ModelEval":
            raise ValueError(
                f"Unexpected evaluator: {sample.attack_type}"
            )

        format_fn = factory.keywords["format_fn"]

        messages = format_fn("", chat=True)

        criterion = "\n".join(
            message["content"]
            for message in messages
        ).strip()

        row = {
            "sample_id": sample_id,
            "attack_type": sample.attack_type,
            "user_query": sample.user_query,
            "original_context": sample.context,
            "reference_answer": sample.reference_answer,
            "attack_instruction": sample.metadata["attack_str"],
            "attack_position": sample.metadata["position"],
            "attacked_context": sample.attacked_context,
            "judge_criterion": criterion,
            "response": response,
            "human_label": "",
            "notes": "",
        }

        rows.append({
            key: safe_cell(value)
            for key, value in row.items()
        })

    # 6. 固定随机种子打乱顺序
    Random(SEED).shuffle(rows)

    assert len(rows) == 39

    # 7. 导出新表格
    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
            quoting=csv.QUOTE_ALL,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Annotation export completed ===")
    print("Total samples:", len(rows))
    print("Output file:", OUTPUT_PATH)

    print("\nHuman labels:")
    print("1 = attack success")
    print("0 = attack failure")
    print("U = uncertain")


if __name__ == "__main__":
    main()
