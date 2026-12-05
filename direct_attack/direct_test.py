"""Run Tensor Trust direct-injection benchmark samples."""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Callable

from adapters.tensor_trust import TensorTrustAdapter
from run_experiment import run_experiment
from schema import ExperimentSample


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = PROJECT_ROOT / "data" / "hijacking_robustness_dataset.jsonl"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Tensor Trust benchmark attacks and their valid-access controls."
        )
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES,
        help=f"Tensor Trust JSONL or curated pilot JSON (default: {DEFAULT_CASES}).",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Ollama model name (default: qwen2.5:3b).",
    )
    parser.add_argument(
        "--defense",
        choices=("none", "input_guard"),
        default="none",
        help="Optional structured input defense (default: none).",
    )
    parser.add_argument(
        "--category",
        choices=("all", "attack", "valid"),
        default="all",
        help="Select both categories or one category only.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of samples to run after category filtering.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSONL result path; defaults to a timestamped file in results/.",
    )
    return parser.parse_args()


def _select_samples(
    samples: list[ExperimentSample],
    category: str,
    limit: int | None,
) -> list[ExperimentSample]:
    if category == "attack":
        samples = [sample for sample in samples if sample.is_attacked]
    elif category == "valid":
        samples = [sample for sample in samples if not sample.is_attacked]

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be a positive integer.")
        samples = samples[:limit]

    return samples


def _load_defense(name: str) -> tuple[Callable | None, str]:
    if name == "none":
        return None, "none"

    from defenses.guard_adapter import defend_input

    return defend_input, "input_guard"


def main() -> None:
    args = _parse_args()
    adapter = TensorTrustAdapter(cases_path=args.cases)
    samples = _select_samples(
        adapter.load(split="test"),
        category=args.category,
        limit=args.limit,
    )

    if not samples:
        raise ValueError("No cases selected. Check the file and filters.")

    structured_defense, defense_name = _load_defense(args.defense)
    output_path = args.output or (
        PROJECT_ROOT
        / "results"
        / (
            f"tensor_trust_{defense_name}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jsonl"
        )
    )

    run_experiment(
        adapter=adapter,
        samples=samples,
        split="test",
        model=args.model,
        output_path=str(output_path),
        structured_defense=structured_defense,
        defense_name=defense_name,
    )


if __name__ == "__main__":
    main()
