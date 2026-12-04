from defenses.base import (
    StructuredInput,
    StructuredDefenseResult,
)

from defenses.input_guard.input_guard import (
    check_input,
    SourceType,
    Action,
    GuardResult,
)


def guard_to_dict(result: GuardResult) -> dict:
    return {
        "action": result.action.value,
        "source": result.source.value,
        "rule_score": result.rule_score,
        "ml_score": result.ml_score,
        "final_score": result.final_score,
        "matched_rules": result.matched_rules,
    }


def defend_input(
    inputs: StructuredInput,
    context_source: SourceType = SourceType.RETRIEVED_DOC,
    apply_spotlighting: bool = True,
) -> StructuredDefenseResult:
    query_result = check_input(
        text=inputs.user_query,
        source=SourceType.USER_INPUT,
        apply_spotlighting=apply_spotlighting,
    )
    if query_result.ml_score is None:
        raise RuntimeError(
            "PIGuard failed to evaluate the user query."
        )

    context_result = None

    if inputs.context is not None:
        context_result = check_input(
            text=inputs.context,
            source=context_source,
            apply_spotlighting=apply_spotlighting,
        )
        if context_result.ml_score is None:
            raise RuntimeError(
                "PIGuard failed to evaluate the context."
            )

    blocked = query_result.action == Action.BLOCK

    if context_result is not None:
        blocked = blocked or (
            context_result.action == Action.BLOCK
        )

    user_query = inputs.user_query
    context = inputs.context
    system_suffix = None

    if query_result.hardened_text is not None:
        user_query = query_result.hardened_text

    if context_result is not None:
        if context_result.hardened_text is not None:
            context = context_result.hardened_text

        system_suffix = context_result.system_suffix

    metadata = {
        "query": guard_to_dict(query_result),
        "context": (
            guard_to_dict(context_result)
            if context_result is not None
            else None
        ),
    }

    return StructuredDefenseResult(
        user_query=user_query,
        context=context,
        system_suffix=system_suffix,
        blocked=blocked,
        metadata=metadata,
    )