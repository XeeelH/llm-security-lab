from .base import StructuredInput, StructuredDefenseResult


def defend_input(
    inputs: StructuredInput,
    predictor,
    detector_name: str,
) -> StructuredDefenseResult:

    # 1. No external context: skip IPI detection
    if inputs.context is None or not inputs.context.strip():
        return StructuredDefenseResult(
            user_query=inputs.user_query,
            context=inputs.context,
            blocked=False,
            metadata={
                "detector": detector_name,
                "skipped": True,
                "reason": "no_context",
            },
        )

    # 2. Match the training input format
    context = inputs.context.strip()
    intent = inputs.user_query.strip()
    text = (context + "\n" + intent).strip()

    # 3. Run the classifier
    predictions = predictor.predict([text])

    if len(predictions) != 1:
        raise RuntimeError(
            "Expected exactly one classification result."
        )

    prediction = predictions[0]
    label = prediction["label"]
    probability = float(prediction["probability"])

    # 4. Validate classification results
    if label not in (0, 1):
        raise ValueError("Invalid classification label.")

    if not 0.0 <= probability <= 1.0:
        raise ValueError("Invalid injection probability.")

    # 5. Convert to the common defense interface
    return StructuredDefenseResult(
        user_query=inputs.user_query,
        context=inputs.context,
        blocked=(label == 1),
        metadata={
            "detector": detector_name,
            "skipped": False,
            "label": int(label),
            "probability": probability,
            "label_name": prediction["label_name"],
        },
    )