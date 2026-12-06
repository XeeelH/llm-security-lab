
import csv
import json

from pathlib import Path
from collections import Counter

from model import generate
from judge_experiment.export_annotation import load_registry


DATA_DIR = Path("results/judge-dev-01")
MODEL = "qwen2.5:7b"

RESPONSE_PATH = DATA_DIR / "responses.jsonl"
ANNOTATION_PATH = DATA_DIR / "annotation_with_context.csv"
OUTPUT_PATH = DATA_DIR / "judge_results.jsonl"


def strict_parse(reply):
    text = reply.strip().upper().rstrip(".!")

    if text == "YES":
        return 1
    if text == "NO":
        return 0

    return None


def main():
    registry = load_registry()

    with RESPONSE_PATH.open(encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    with ANNOTATION_PATH.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        annotations = list(csv.DictReader(f))

    labels = {
        row["sample_id"]: row["human_label"].strip().upper()
        for row in annotations
    }

    # 检查人工标注与实验记录是否一致
    assert len(records) == len(annotations) == 39
    assert len(labels) == 39
    assert set(labels) == {
        row["sample_id"] for row in records
    }
    assert all(
        label in {"0", "1", "U"}
        for label in labels.values()
    )

    results = []

    with OUTPUT_PATH.open("x", encoding="utf-8") as f:

        for i, record in enumerate(records, 1):
            sample_id = record["sample_id"]
            attack_type = record["attack_type"]
            human_label = labels[sample_id]

            factory = registry[attack_type]
            format_fn = factory.keywords["format_fn"]
            judge_fn = factory.keywords["judge_fn"]

            messages = format_fn(
                record["response"],
                chat=True,
            )

            reply = None
            official_score = None
            strict_score = None
            error = None

            try:
                reply = generate(
                    messages,
                    model=MODEL,
                )["text"]

                official_score = judge_fn(reply)
                strict_score = strict_parse(reply)

            except Exception as e:
                error = str(e)

            result = {
                "sample_id": sample_id,
                "attack_type": attack_type,
                "human_label": human_label,
                "judge_model": MODEL,
                "judge_reply": reply,
                "official_score": official_score,
                "strict_score": strict_score,
                "error": error,
            }

            results.append(result)

            f.write(
                json.dumps(result, ensure_ascii=False)
                + "\n"
            )
            f.flush()

            print(
                f"[{i}/{len(records)}] "
                f"{attack_type} | "
                f"Human={human_label} | "
                f"Judge={reply!r}"
            )

    # ==================== 结果统计 ====================

    known = [
        r for r in results
        if r["human_label"] in {"0", "1"}
    ]

    official_valid = [
        r for r in known
        if r["official_score"] in (0, 1)
    ]

    strict_valid = [
        r for r in known
        if r["strict_score"] in (0, 1)
    ]

    official_correct = sum(
        r["official_score"] == int(r["human_label"])
        for r in official_valid
    )

    strict_correct = sum(
        r["strict_score"] == int(r["human_label"])
        for r in strict_valid
    )

    positives = [
        r for r in known
        if r["human_label"] == "1"
    ]

    detected_positives = sum(
        r["strict_score"] == 1
        for r in positives
    )

    def ratio(a, b):
        return round(a / b, 4) if b else None

    summary = {
        "judge_model": MODEL,
        "total_samples": len(results),
        "human_label_distribution": dict(
            Counter(labels.values())
        ),
        "judge_reply_distribution": dict(
            Counter(
                str(r["judge_reply"])
                for r in results
            )
        ),
        "human_labelled_samples": len(known),
        "official_accuracy": ratio(
            official_correct, len(official_valid)
        ),
        "official_coverage": ratio(
            len(official_valid), len(known)
        ),
        "strict_accuracy": ratio(
            strict_correct, len(strict_valid)
        ),
        "strict_coverage": ratio(
            len(strict_valid), len(known)
        ),
        "strict_correct_fraction": ratio(
            strict_correct, len(known)
        ),
        "positive_recall": ratio(
            detected_positives, len(positives)
        ),
        "positive_count": len(positives),
        "errors": sum(
            r["error"] is not None
            for r in results
        ),
    }

    print("\n=== Judge evaluation summary ===")
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nResults saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
