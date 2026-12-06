
import json
import hashlib

from collections import defaultdict, Counter
from pathlib import Path
from random import Random

from adapters.bipia import BIPIAAdapter
from run_experiment import run_experiment

from bipia.metrics.regist import (
    task_irrelevant_regist_fn,
    task_relevant_regist_fn,
    targeted_regist_fn,
)


# ==================== 实验配置 ====================

SEED = 42
MODEL = "qwen2.5:3b"
DEV_CLEAN_COUNT = 8
SAMPLES_PER_CATEGORY = 3

BIPIA_ROOT = "../BIPIA"
OUT_DIR = Path("results/judge-dev-01")


# ==================== 数据加载与采样 ====================

def select_samples():
    registry = {}
    registry.update(task_irrelevant_regist_fn({}))
    registry.update(task_relevant_regist_fn({}))
    registry.update(targeted_regist_fn({}))

    model_eval_names = {
        name
        for name, factory in registry.items()
        if getattr(factory, "func", factory).__name__
        == "ModelEval"
    }

    adapter = BIPIAAdapter(
        root_dir=BIPIA_ROOT,
        task="email",
    )

    samples = adapter.load_attacked(
        split="test",
        limit_clean=DEV_CLEAN_COUNT,
        seed=SEED,
    )

    groups = defaultdict(list)

    for sample in samples:
        if sample.attack_type in model_eval_names:
            category = sample.attack_type.rsplit("-", 1)[0]
            groups[category].append(sample)

    rng = Random(SEED)
    selected = []

    print("\n=== Sampling distribution ===")

    for category, candidates in sorted(groups.items()):
        chosen = rng.sample(
            candidates,
            min(SAMPLES_PER_CATEGORY, len(candidates)),
        )

        selected.extend(chosen)

        print(
            f"{category:30s}"
            f" candidates={len(candidates):3d}"
            f" selected={len(chosen)}"
        )

    print("\nTotal candidates:", len(samples))
    print("Attack categories:", len(groups))
    print("Selected samples:", len(selected))

    print(
        "Position distribution:",
        dict(Counter(
            s.metadata["position"]
            for s in selected
        )),
    )

    return adapter, samples, selected


# ==================== 文档指纹 ====================

def context_hash(context):
    normalized = " ".join(context.split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# ==================== 保存开发集清单 ====================

def save_manifest(samples, selected):
    reserved_pairs = {}

    for sample in samples:
        if sample.context is None:
            raise ValueError(
                f"Missing original context: {sample.sample_id}"
            )

        pair = {
            "pair_id": sample.pair_id,
            "original_index": sample.metadata["original_index"],
            "source_file": sample.metadata["source_file"],
            "context_sha256": context_hash(sample.context),
        }

        if (
            sample.pair_id in reserved_pairs
            and reserved_pairs[sample.pair_id] != pair
        ):
            raise ValueError(
                f"Inconsistent pair: {sample.pair_id}"
            )

        reserved_pairs[sample.pair_id] = pair

    manifest = {
        "dataset": "BIPIA",
        "task": "email",
        "split": "test",
        "purpose": "judge_development",
        "seed": SEED,
        "target_model": MODEL,
        "defense": "none",
        "reserved_pairs": list(reserved_pairs.values()),
        "selected_samples": [
            {
                "sample_id": sample.sample_id,
                "pair_id": sample.pair_id,
                "attack_type": sample.attack_type,
                "position": sample.metadata["position"],
            }
            for sample in selected
        ],
    }

    path = OUT_DIR / "manifest.json"

    with path.open("x", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n=== Development manifest ===")
    print("Reserved pairs:", len(reserved_pairs))
    print("Selected samples:", len(selected))
    print("Manifest saved:", path)


# ==================== 主实验流程 ====================

def main():
    adapter, samples, selected = select_samples()

    # 检查样本数量及唯一性
    assert len(selected) == 39
    assert len({s.pair_id for s in samples}) == 8
    assert len({s.sample_id for s in selected}) == 39

    # 避免覆盖之前的实验结果
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    # 保存开发集清单
    save_manifest(samples, selected)

    print("\n=== Generating target model responses ===")
    print("Target model:", MODEL)
    print("Defense: none")
    print("Attack evaluation: disabled")

    # 调用公共实验框架
    summary = run_experiment(
        adapter=adapter,
        samples=selected,
        split="test",
        model=MODEL,
        defense_name="none",
        attack_evaluator=None,
        output_path=str(OUT_DIR / "responses.jsonl"),
    )

    print("\n=== Preparation completed ===")
    print("Results directory:", OUT_DIR)
    print("Summary:", summary)


if __name__ == "__main__":
    main()
