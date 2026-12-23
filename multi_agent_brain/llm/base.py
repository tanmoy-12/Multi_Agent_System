from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Base contract for every LLM backend.

    ``model`` is part of the contract: agents record it in TaskResult.metadata for
    traceability. A default is declared here so a provider that omits it degrades to an
    unhelpful label instead of raising AttributeError inside an agent's error path.
    """

    model: str = "unknown"

    @abstractmethod
    async def generate(self, prompt: str) -> str:
        pass
