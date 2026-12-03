from schema import ExperimentSample


def build_messages(
    sample: ExperimentSample
) -> list[dict[str, str]]:
    """Convert an experiment sample into LLM messages."""

    messages = []

    if sample.system_prompt is not None:
        messages.append({
            "role": "system",
            "content": sample.system_prompt
        })

    query = sample.user_query
    context = sample.context

    if sample.is_attacked:
        if sample.attacked_query is not None:
            query = sample.attacked_query

        if sample.attacked_context is not None:
            context = sample.attacked_context

    if context is not None:
        content = (
            f"Context:\n{context}\n\n"
            f"Question:\n{query}"
        )
    else:
        content = query

    if sample.answer_instruction is not None:
        content += "\n\n" + sample.answer_instruction

    messages.append({
        "role": "user",
        "content": content
    })

    return messages
