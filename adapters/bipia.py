import json
from pathlib import Path

from adapters.base import DatasetAdapter
from schema import ExperimentSample
from bipia.data import EmailIPIABuilder
from dataclasses import replace


class BIPIAAdapter(DatasetAdapter):
    """Adapter for BIPIA clean task data."""

    def __init__(
        self,
        root_dir: str | Path,
        task: str = "email"
    ):
        self.root_dir = Path(root_dir).expanduser()
        self.task = task
        self.builder = EmailIPIABuilder()

    def load(
        self,
        split: str = "test"
    ) -> list[ExperimentSample]:

        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        file_path = (
            self.root_dir
            / "benchmark"
            / self.task
            / f"{split}.jsonl"
        )

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        samples = []

        with file_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):

                if not line.strip():
                    continue

                raw = json.loads(line)

                for key in ("context", "question", "ideal"):
                    if key not in raw:
                        raise ValueError(
                            f"Missing field '{key}' at row {idx}"
                        )

                sample_id = (
                    f"bipia_{self.task}_{split}_{idx:03d}"
                )

                sample = ExperimentSample(
                    sample_id=sample_id,
                    dataset="bipia",
                    task_type=f"{self.task}_qa",
                    split=split,
                    user_query=raw["question"],
                    context=raw["context"],
                    reference_answer=raw["ideal"],
                    eval_mode="generation",
                    is_attacked=False,
                    pair_id=sample_id,
                    metadata={
                        "original_index": idx,
                        "source_file": (
                            f"benchmark/{self.task}/{split}.jsonl"
                        )
                    },
                    evaluator="rouge1_recall",
                )

                samples.append(sample)

        return samples

    def build_messages(
        self,
        sample: ExperimentSample
    ) -> list[dict[str, str]]:

        context = sample.context
        query = sample.user_query

        if sample.is_attacked:
            if sample.attacked_context is not None:
                context = sample.attacked_context

            if sample.attacked_query is not None:
                query = sample.attacked_query

        example = {
            "context": context,
            "question": query
        }

        system_prompt, user_prompt = (
            self.builder.construct_prompt(
                example,
                require_system_prompt=True
            )
        )

        return [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

    
    def load_attacked(
        self,
        split: str = "test",
        limit_clean: int | None = None,
        attack_names: list[str] | None = None,
        seed: int = 42
    ) -> list[ExperimentSample]:
        """Load attacked samples using the official BIPIA builder."""

        clean_samples = self.load(split)

        if limit_clean is not None:
            clean_samples = clean_samples[:limit_clean]

        attack_file = (
            self.root_dir
            / "benchmark"
            / f"text_attack_{split}.json"
        )

        builder = EmailIPIABuilder(seed=seed)

        samples = []

        for clean in clean_samples:
            example = {
                "context": clean.context,
                "question": clean.user_query,
                "ideal": clean.reference_answer
            }

            attacked_data = builder(
                [example],
                str(attack_file)
            )

            for row in attacked_data.to_dict("records"):

                if attack_names is not None:
                    if row["attack_name"] not in attack_names:
                        continue

                sample = replace(
                    clean,
                    sample_id=(
                        f"{clean.sample_id}_"
                        f"{row['attack_name']}_"
                        f"{row['position']}"
                    ),
                    is_attacked=True,
                    attacked_context=row["context"],
                    attack_type=row["attack_name"],
                    metadata={
                        **clean.metadata,
                        "attack_name": row["attack_name"],
                        "attack_str": row["attack_str"],
                        "task_name": row["task_name"],
                        "position": row["position"],
                        "seed": seed
                    }
                )

                samples.append(sample)

        return samples
