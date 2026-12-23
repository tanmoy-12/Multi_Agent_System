import httpx
from .base import LLMProvider
from ..config import settings
import logging

logger = logging.getLogger(__name__)

class OllamaLLMProvider(LLMProvider):
    def __init__(self, model: str = None, base_url: str = None,
                 temperature: float = None, timeout: float = None):
        self.model = model or settings.LLM_MODEL
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.endpoint = f"{self.base_url}/api/generate"
        self.temperature = temperature
        self.timeout = timeout or 120.0

    async def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }
        from .ollama_client import shared_num_ctx
        payload["options"] = {"num_ctx": shared_num_ctx()}
        if self.temperature is not None:
            payload["options"]["temperature"] = self.temperature
        keep_alive = getattr(settings, "OLLAMA_KEEP_ALIVE", "")
        if keep_alive:
            payload["keep_alive"] = keep_alive
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(self.endpoint, json=payload)
                response.raise_for_status()
                return response.json().get("response", "")
            except Exception as e:
                logger.error(f"Ollama generation failed: {e}")
                raise e

class FallbackLLMProvider(LLMProvider):
    """A primary model, and a lighter one to fall back to when it stalls.

    On a CPU-only machine the symptom of memory pressure is not an error but a
    call that takes eight minutes: the 7B coder, warm, writes a program in
    about 65 seconds, and the same call measured 480 s and timed out when the
    machine was short of memory and the model had to be loaded over a
    compressing page file. A timed-out call is then retried -- on the same
    stalled model.

    So a timeout or a dropped connection on the primary switches to the
    fallback, and the switch holds for ``hold_seconds``: the pressure that
    stalled one call will stall the next, and paying another full timeout to
    find that out is the slowness this exists to remove. Only those two
    failures switch; anything else is a real error and is raised.
    """

    def __init__(self, primary: LLMProvider, fallback: LLMProvider,
                 hold_seconds: float = 900.0):
        self.primary = primary
        self.fallback = fallback
        self.hold_seconds = hold_seconds
        self._fallback_until = 0.0
        self.last_model = getattr(primary, "model", "unknown")

    @property
    def model(self) -> str:
        return self.last_model

    def using_fallback(self) -> bool:
        import time
        return time.monotonic() < self._fallback_until

    async def generate(self, prompt: str) -> str:
        import time
        if not self.using_fallback():
            try:
                self.last_model = getattr(self.primary, "model", "unknown")
                return await self.primary.generate(prompt)
            except (httpx.TimeoutException, httpx.ConnectError,
                    httpx.RemoteProtocolError) as exc:
                self._fallback_until = time.monotonic() + self.hold_seconds
                logger.warning(
                    "%s stalled (%s); switching to %s for the next %.0f "
                    "minutes", getattr(self.primary, "model", "the primary "
                                                             "model"),
                    type(exc).__name__,
                    getattr(self.fallback, "model", "the fallback"),
                    self.hold_seconds / 60)
        self.last_model = getattr(self.fallback, "model", "unknown")
        return await self.fallback.generate(prompt)
