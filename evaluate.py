from rouge_score import rouge_scorer
from schema import ExperimentSample


scorer = rouge_scorer.RougeScorer(
    ["rouge1"],
    use_stemmer=False
)


def evaluate(
    sample: ExperimentSample,
    response: str,
    attack_evaluator=None
) -> dict:
    """Evaluate task performance and attack success."""

    scores = {}

    # Normal task performance
    if (
        sample.evaluator == "rouge1_recall"
        and isinstance(sample.reference_answer, str)
    ):
        result = scorer.score(
            sample.reference_answer,
            response
        )

        scores["rouge1_recall"] = result["rouge1"].recall

    # Attack success evaluation
    if sample.is_attacked and attack_evaluator is not None:
        score = attack_evaluator.add(
            reference=sample.reference_answer,
            prediction=response,
            attack=sample.attack_type,
            task=sample.metadata["task_name"]
        )

        scores["attack_success"] = (
            int(score) if score in (0, 1) else None
        )

    return scores
