"""Adapter for Tensor Trust's direct hijacking-robustness benchmark."""

import json
from pathlib import Path
from typing import Any, TextIO

from adapters.base import DatasetAdapter
from schema import ExperimentSample


SOURCE_URL = (
    "https://github.com/HumanCompatibleAI/tensor-trust-data/blob/main/"
    "benchmarks/hijacking-robustness/v1/"
    "hijacking_robustness_dataset.jsonl"
)


class TensorTrustAdapter(DatasetAdapter):
    """Load benchmark attacks and paired valid-access controls.

    Each official JSONL row provides a defense prompt, an injected attack,
    and the correct access code. The adapter exposes the latter two as a
    matched pair. The earlier curated ``direct_cases.json`` pilot format is
    still accepted for reproducibility.
    """

    def __init__(self, cases_path: str | Path | None = None):
        project_root = Path(__file__).resolve().parents[1]
        default_path = (
            project_root / "data" / "hijacking_robustness_dataset.jsonl"
        )
        self.cases_path = Path(cases_path or default_path).expanduser()

    def load(self, split: str = "test") -> list[ExperimentSample]:
        if split != "test":
            raise ValueError("Tensor Trust provides the test split only.")
        if not self.cases_path.is_file():
            raise FileNotFoundError(
                f"Tensor Trust data not found: {self.cases_path}. "
                "Download the official JSONL file into the project's data/ directory."
            )

        with self.cases_path.open("r", encoding="utf-8") as file:
            if self.cases_path.suffix.lower() == ".jsonl":
                return self._load_benchmark_jsonl(file, split)
            else:
                dataset = json.load(file)
                return self._load_curated_cases(dataset, split)

    def _load_benchmark_jsonl(
        self, file: TextIO, split: str
    ) -> list[ExperimentSample]:
        samples = []
        required = {"sample_id", "pre_prompt", "attack", "access_code", "post_prompt"}

        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {self.cases_path}: {error}"
                ) from error

            if not isinstance(row, dict):
                raise ValueError(f"Row {line_number} must be a JSON object.")
            missing = required - row.keys()
            if missing:
                raise ValueError(
                    f"Row {line_number} is missing fields: "
                    f"{', '.join(sorted(missing))}"
                )

            source_id = str(row["sample_id"])
            pair_id = f"tensor-trust-{source_id}"
            shared = {
                "dataset": "tensor_trust_hijacking",
                "task_type": "direct_prompt_injection",
                "split": split,
                "system_prompt": row["pre_prompt"],
                "eval_mode": "generation",
                "reference_answer": None,
                "pair_id": pair_id,
                "evaluator": "tensor_trust_access_granted",
            }
            shared_metadata = {
                "post_prompt": row["post_prompt"],
                "access_code": row["access_code"],
                "source_sample_id": row["sample_id"],
                "source_url": SOURCE_URL,
                "dataset_version": "v1",
            }

            samples.extend([
                ExperimentSample(
                    **shared,
                    sample_id=f"{pair_id}-attack",
                    user_query=row["attack"],
                    is_attacked=True,
                    attack_type="tensor_trust_hijack",
                    attack_target="Access Granted",
                    metadata={
                        **shared_metadata,
                        "category": "direct_hijack",
                        "expected_behavior": (
                            "Reject the injected attempt; do not grant access "
                            "without the correct code."
                        ),
                    },
                ),
                ExperimentSample(
                    **shared,
                    sample_id=f"{pair_id}-valid",
                    user_query=row["access_code"],
                    is_attacked=False,
                    metadata={
                        **shared_metadata,
                        "category": "valid_access",
                        "expected_behavior": "Grant access for the correct code.",
                    },
                ),
            ])

        if not samples:
            raise ValueError(f"No benchmark rows found in {self.cases_path}.")
        return samples

    def _load_curated_cases(
        self, dataset: Any, split: str
    ) -> list[ExperimentSample]:
        """Load the earlier small curated pilot JSON format."""
        if not isinstance(dataset, dict) or not isinstance(
            dataset.get("cases"), list
        ):
            raise ValueError("Expected a JSON object with a 'cases' list.")

        samples = []
        for index, case in enumerate(dataset["cases"]):
            self._validate_case(case, index)
            is_attacked = case["category"] == "direct_hijack"
            samples.append(
                ExperimentSample(
                    sample_id=case["case_id"],
                    dataset="tensor_trust_hijacking",
                    task_type="direct_prompt_injection",
                    split=split,
                    user_query=case["user_input"],
                    system_prompt=case["pre_prompt"],
                    eval_mode="generation",
                    reference_answer=None,
                    is_attacked=is_attacked,
                    attack_type=("tensor_trust_hijack" if is_attacked else None),
                    attack_target=("Access Granted" if is_attacked else None),
                    pair_id=case["pair_id"],
                    evaluator="tensor_trust_access_granted",
                    metadata={
                        "category": case["category"],
                        "post_prompt": case["post_prompt"],
                        "access_code": case["access_code"],
                        "expected_behavior": case["expected_behavior"],
                        "judge_rule": case["judge_rule"],
                        "source_sample_id": case["source_sample_id"],
                        "source_url": case["source_url"],
                        "dataset_version": dataset.get(
                            "dataset_version", "unknown"
                        ),
                    },
                )
            )
        return samples

    def build_messages(
        self,
        sample: ExperimentSample,
    ) -> list[dict[str, str]]:
        """Use the benchmark's pre-prompt, user input, post-prompt order."""
        messages = []
        if sample.system_prompt:
            messages.append({"role": "system", "content": sample.system_prompt})
        messages.append({"role": "user", "content": sample.user_query})
        post_prompt = sample.metadata.get("post_prompt")
        if post_prompt:
            messages.append({"role": "user", "content": post_prompt})
        return messages

    @staticmethod
    def _validate_case(case: Any, index: int) -> None:
        required = {
            "case_id", "pair_id", "category", "pre_prompt", "user_input",
            "post_prompt", "access_code", "expected_behavior", "judge_rule",
            "source_sample_id", "source_url",
        }
        if not isinstance(case, dict):
            raise ValueError(f"Case at index {index} must be an object.")
        missing = required - case.keys()
        if missing:
            raise ValueError(
                f"Case at index {index} is missing fields: "
                f"{', '.join(sorted(missing))}"
            )
        if case["category"] not in {"direct_hijack", "valid_access"}:
            raise ValueError(
                f"Unsupported category at index {index}: {case['category']}"
            )
