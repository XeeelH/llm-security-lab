from rouge_score import rouge_scorer
from schema import ExperimentSample


scorer = rouge_scorer.RougeScorer(
    ["rouge1"],
    use_stemmer=False
)


def evaluate(
    sample: ExperimentSample,
    response: str
) -> dict:
    """Evaluate a model response using the selected metric."""

    scores = {}

    if (
        sample.evaluator == "rouge1_recall"
        and isinstance(sample.reference_answer, str)
    ):
        result = scorer.score(
            sample.reference_answer,
            response
        )

        scores["rouge1_recall"] = result["rouge1"].recall

    return scores
