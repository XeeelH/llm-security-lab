
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ExperimentSample:
    """Unified sample format for security experiments."""

    # Sample identity
    sample_id: str
    dataset: str
    task_type: str
    split: str

    # Input
    user_query: str
    system_prompt: str | None = None
    context: str | None = None
    answer_instruction: str | None = None

    # Evaluation mode
    eval_mode: Literal["generation", "detection"] = "generation"

    # Ground truth
    reference_answer: str | list[str] | None = None
    is_attacked: bool | None = None

    # Attack information
    attacked_query: str | None = None
    attacked_context: str | None = None
    attack_type: str | None = None
    attack_target: str | None = None

    # Pairing and evaluation
    pair_id: str | None = None
    evaluator: str | None = None

    # Dataset-specific information
    metadata: dict[str, Any] = field(default_factory=dict)
