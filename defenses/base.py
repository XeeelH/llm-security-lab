from dataclasses import dataclass, field


@dataclass(frozen=True)
class StructuredInput:
    user_query: str
    context: str | None = None


@dataclass
class StructuredDefenseResult:
    user_query: str
    context: str | None = None
    system_suffix: str | None = None
    blocked: bool = False
    metadata: dict = field(default_factory=dict)