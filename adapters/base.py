from abc import ABC, abstractmethod

from schema import ExperimentSample
from prompt import build_messages


class DatasetAdapter(ABC):
    """Base interface for all dataset adapters."""

    @abstractmethod
    def load(
        self,
        split: str = "test"
    ) -> list[ExperimentSample]:
        raise NotImplementedError

    def build_messages(
        self,
        sample: ExperimentSample
    ) -> list[dict[str, str]]:
        return build_messages(sample)
