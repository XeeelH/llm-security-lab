import json
from pathlib import Path
from collections import defaultdict
from statistics import mean

from tqdm import tqdm

from adapters.base import DatasetAdapter
from model import generate
from evaluate import evaluate


def run_experiment(
    adapter: DatasetAdapter,
    output_path: str,
    split: str = "test",
    model: str = "qwen2.5:3b",
    limit: int | None = None
) -> dict:
    """Run and evaluate an experiment."""

    samples = adapter.load(split=split)

    if limit is not None:
        samples = samples[:limit]

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = defaultdict(list)
    latencies = []

    with output_path.open("x", encoding="utf-8") as f:

        for sample in tqdm(samples):

            messages = adapter.build_messages(sample)

            result = generate(
                messages=messages,
                model=model
            )

            scores = evaluate(
                sample,
                result["text"]
            )

            record = {
                "sample_id": sample.sample_id,
                "pair_id": sample.pair_id,
                "dataset": sample.dataset,
                "task_type": sample.task_type,
                "split": sample.split,
                "is_attacked": sample.is_attacked,
                "attack_type": sample.attack_type,
                "model": model,
                "messages": messages,
                "reference_answer": sample.reference_answer,
                "response": result["text"],
                "latency": result["latency"],
                "prompt_tokens": result["prompt_tokens"],
                "generated_tokens": result["generated_tokens"],
                "scores": scores
            }

            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )
            f.flush()

            latencies.append(result["latency"])

            for key, value in scores.items():
                if isinstance(value, (int, float)):
                    metrics[key].append(value)

    summary = {
        "model": model,
        "split": split,
        "num_samples": len(samples),
        "avg_latency": (
            mean(latencies) if latencies else None
        ),
        "metrics": {
            key: mean(values)
            for key, values in metrics.items()
        },
        "metric_counts": {
            key: len(values)
            for key, values in metrics.items()
        }
    }

    print(json.dumps(summary, indent=2))

    return summary
