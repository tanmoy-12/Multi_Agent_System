from abc import ABC, abstractmethod
from typing import List


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        pass

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed many texts at once.

        The default loops, so existing providers keep working unchanged. Providers backed
        by a real model should override this: encoding a few hundred document chunks one
        call at a time is dominated by per-call overhead.
        """
        return [self.embed(text) for text in texts]
