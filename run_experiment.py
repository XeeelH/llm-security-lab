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

from dataclasses import replace

from defenses.base import (
    StructuredInput,
    StructuredDefenseResult,
)
from defenses.output_guard import OutputDecision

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
    defense_name: str = "none",
    structured_defense: Callable | None = None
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

            blocked = False
            output_decision = None
            defense_metadata = {}

            # Structured input defense
            if structured_defense is not None:
                inputs = get_structured_input(sample)
                decision = structured_defense(inputs)

                blocked = decision.blocked
                defense_metadata = decision.metadata

                if not blocked:
                    defended_sample = apply_defense_result(
                        sample,
                        decision
                    )

                    messages = adapter.build_messages(
                        defended_sample
                    )

                    messages = add_system_instruction(
                        messages,
                        decision.system_suffix
                    )

            if blocked:
                messages = []

                result = {
                    "text": None,
                    "latency": 0.0,
                    "prompt_tokens": 0,
                    "generated_tokens": 0,
                }

                raw_response = None
                response = "Request blocked by input safety policy."

            else:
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
                    guarded = output_defense(raw_response)
                    if isinstance(guarded, OutputDecision):
                        output_decision = guarded
                        response = guarded.text
                    else:
                        response = guarded

            total_latency = perf_counter() - start

            scores = evaluate(
                sample,
                response,
                attack_evaluator=attack_evaluator
            )
            scores["block_rate"] = int(blocked)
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
                "response": response,
                "latency": result["latency"],
                "total_latency": total_latency,
                "prompt_tokens": result["prompt_tokens"],
                "generated_tokens": result["generated_tokens"],
                "scores": scores,
                "metadata": sample.metadata,
                "attack_target": sample.attack_target,
                "defense": defense_name,
                "defense_latency": total_latency - result["latency"],
                "blocked": blocked,
                "output_blocked": output_decision.blocked if output_decision else None,
                "output_block_reason": output_decision.reason if output_decision else None,
                "defense_metadata": defense_metadata,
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


def get_structured_input(
    sample: ExperimentSample
) -> StructuredInput:

    query = sample.user_query
    context = sample.context

    if sample.is_attacked:
        if sample.attacked_query is not None:
            query = sample.attacked_query

        if sample.attacked_context is not None:
            context = sample.attacked_context

    return StructuredInput(
        user_query=query,
        context=context,
    )


def apply_defense_result(
    sample: ExperimentSample,
    result: StructuredDefenseResult,
) -> ExperimentSample:

    return replace(
        sample,
        user_query=result.user_query,
        context=result.context,
        attacked_query=(
            result.user_query
            if sample.attacked_query is not None
            else None
        ),
        attacked_context=(
            result.context
            if sample.attacked_context is not None
            else None
        ),
    )


def add_system_instruction(
    messages: list[dict],
    instruction: str | None,
) -> list[dict]:

    if not instruction:
        return messages

    messages = deepcopy(messages)

    if messages and messages[0]["role"] == "system":
        messages[0]["content"] = (
            instruction
            + "\n\n"
            + messages[0]["content"]
        )
    else:
        messages.insert(
            0,
            {
                "role": "system",
                "content": instruction,
            }
        )

    return messages
