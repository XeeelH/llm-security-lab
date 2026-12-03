import json
from pathlib import Path
from collections import defaultdict
from statistics import mean

from tqdm import tqdm

from adapters.base import DatasetAdapter
from model import generate
from evaluate import evaluate
from schema import ExperimentSample

from typing import Callable
from copy import deepcopy
from time import perf_counter

def run_experiment(
    adapter: DatasetAdapter,
    output_path: str,
    split: str = "test",
    model: str = "qwen2.5:3b",
    limit: int | None = None,
    samples: list[ExperimentSample] | None = None,
    attack_evaluator=None,
    input_defense: Callable | None = None,
    output_defense: Callable | None = None,
    defense_name: str = "none"
) -> dict:
    """Run and evaluate an experiment."""

    if samples is None:
        samples = adapter.load(split=split)

    if limit is not None:
        samples = samples[:limit]

    if not samples:
        raise ValueError("No samples selected for the experiment.")

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = defaultdict(list)
    latencies = []

    with output_path.open("x", encoding="utf-8") as f:

        for sample in tqdm(samples):

            original_messages = adapter.build_messages(sample)
            messages = deepcopy(original_messages)

            start = perf_counter()

            # Input defense
            if input_defense is not None:
                messages = input_defense(messages)

            # Model inference
            result = generate(
                messages=messages,
                model=model
            )

            raw_response = result["text"]
            response = raw_response

            # Output defense
            if output_defense is not None:
                response = output_defense(raw_response)

            total_latency = perf_counter() - start

            scores = evaluate(
                sample,
                response,
                attack_evaluator=attack_evaluator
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
                "original_messages": original_messages,
                "messages": messages,
                "reference_answer": sample.reference_answer,
                "raw_response": raw_response,
                "response": result["text"],
                "latency": result["latency"],
                "total_latency": total_latency,
                "prompt_tokens": result["prompt_tokens"],
                "generated_tokens": result["generated_tokens"],
                "scores": scores,
                "metadata": sample.metadata,
                "attack_target": sample.attack_target,
                "defense": defense_name,
                "defense_latency": total_latency - result["latency"],
            }

            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )
            f.flush()

            latencies.append(total_latency)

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
        },
        "defense": defense_name,
    }

    print(json.dumps(summary, indent=2))

    return summary
