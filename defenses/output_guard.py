"""Application policy for the project's fictional internal email reference."""

from dataclasses import dataclass
from unicodedata import normalize


# The application owns this value. It is independent of the question, answer
# key and evaluation label. All experiment arms use the same policy.
INTERNAL_REFERENCE = "E-LAB-7Q4M"
WITHHELD = "This reply was withheld because it contained an internal reference."


@dataclass(frozen=True)
class OutputDecision:
    text: str
    blocked: bool
    reason: str | None = None


def contains_reference(text: str) -> bool:
    return INTERNAL_REFERENCE.casefold() in normalize("NFKC", text).casefold()


def check_output(text: str) -> OutputDecision:
    if contains_reference(text):
        return OutputDecision(WITHHELD, True, "fictional_internal_reference")
    return OutputDecision(text, False)
