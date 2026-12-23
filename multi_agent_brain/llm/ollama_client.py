"""Shared Ollama HTTP client.

Separate from ``llm/ollama.py``: that provider hardcodes ``format: "json"`` on every
request, which is correct for the coding agent but destroys an OCR transcription or a
plain-prose answer. This client controls the response format per call, carries the
``images`` field the vision endpoint needs, and reports whether a model can accept images
at all. Everything it talks to is the local Ollama daemon.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from ..config import settings

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- the gate
#
# One Ollama daemon serves every agent, and the scheduler runs agents in parallel. The
# installed models do not fit in memory together -- qwen2.5-coder:7b (4.7 GB) for the
# coding agent, llama3.2 (2.0 GB) for vision, analysis and reasoning, moondream (1.7 GB)
# for images, against about 4 GB free on a 16.9 GB machine. When several agents ask at
# once, Ollama evicts one model to load the next and reloads it moments later; the
# reloading costs far more than the work, and a request can time out having computed
# nothing.
#
# So requests are gated process-wide rather than per agent: an agent object cannot know
# what the other three are doing, and each building its own limit would not compose. The
# gate bounds concurrent requests, not total work, so nothing is dropped -- a request
# waits its turn instead of racing the others into a reload storm.
#
# The semaphore is created lazily because it binds to the running event loop, and the
# scheduler creates its loop after the agents are constructed.
_gate: Optional[asyncio.Semaphore] = None
_gate_loop: Optional[asyncio.AbstractEventLoop] = None
_gate_limit: Optional[int] = None


def _request_gate() -> Optional[asyncio.Semaphore]:
    """The process-wide limit on concurrent Ollama requests, or None if disabled."""
    global _gate, _gate_loop, _gate_limit

    limit = max(0, int(getattr(settings, "OLLAMA_MAX_CONCURRENT_REQUESTS", 1) or 0))
    if limit <= 0:
        return None  # 0 disables the gate

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    # Rebuild when the loop changes (each scheduler run, and every test) or when the
    # configured limit changes; a semaphore bound to a closed loop would never release.
    if _gate is None or _gate_loop is not loop or _gate_limit != limit:
        _gate = asyncio.Semaphore(limit)
        _gate_loop = loop
        _gate_limit = limit
    return _gate

def shared_num_ctx(requested: Optional[int] = None) -> int:
    """The context window to load a model with.

    Ollama allocates a model's KV cache when it loads it, so a request for the
    same model with a *different* ``num_ctx`` makes the daemon unload and
    reload it. The brain asked with no ``num_ctx`` (the daemon's 4096) and the
    agents asked for 8192, so the same model was loaded twice per run -- on a
    CPU-only machine with 2 GB free, a reload under memory pressure was
    measured at 140 seconds.

    Every request therefore uses one size, ``OLLAMA_NUM_CTX``, unless a caller
    genuinely needs more, in which case the larger of the two is used so the
    size only ever grows within a run rather than flapping.
    """
    shared = int(getattr(settings, "OLLAMA_NUM_CTX", 0) or 0)
    if not shared:
        return int(requested or 8192)
    return max(shared, int(requested or 0))


# Model families known to accept images. Used only as a fallback when the Ollama daemon
# does not report capabilities (older builds); the live probe is preferred.
_KNOWN_VISION_FAMILIES = (
    "moondream", "llava", "bakllava", "llama3.2-vision", "llama4", "minicpm-v",
    "qwen2-vl", "qwen2.5vl", "qwen3-vl", "granite3.2-vision", "gemma3", "mistral-small3",
)


class VisionBackendError(RuntimeError):
    """Raised when the local model cannot be reached or returns nothing usable."""


@dataclass
class VisionCapability:
    model: str
    available: bool
    supports_images: bool
    detail: str = ""


class OllamaClient:
    """Thin, explicit client over the local Ollama HTTP API."""

    def __init__(self, model: str, base_url: Optional[str] = None,
                 timeout: Optional[float] = None, temperature: float = 0.0):
        self.model = model
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.timeout = timeout or settings.VISION_LLM_TIMEOUT
        self.temperature = temperature

    async def generate(self, prompt: str, *, system: Optional[str] = None,
                       images: Optional[List[bytes]] = None,
                       json_format: bool = False,
                       json_schema: Optional[Dict[str, Any]] = None,
                       num_ctx: Optional[int] = None,
                       max_tokens: Optional[int] = None,
                       allow_empty: bool = False) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system
        if json_schema:
            # Structured output: the daemon constrains decoding to the schema,
            # so an ``enum`` field cannot come back as a value outside it. For
            # a 3B model choosing among six agent names this is the difference
            # between "usually right" and "always one of the six".
            payload["format"] = json_schema
        elif json_format:
            payload["format"] = "json"
        payload["options"]["num_ctx"] = shared_num_ctx(num_ctx)
        keep_alive = getattr(settings, "OLLAMA_KEEP_ALIVE", "")
        if keep_alive:
            payload["keep_alive"] = keep_alive
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        if images:
            payload["images"] = [base64.b64encode(raw).decode("ascii") for raw in images]

        gate = _request_gate()
        if gate is not None:
            async with gate:
                data = await self._post(payload)
        else:
            data = await self._post(payload)

        text = (data.get("response") or "").strip()
        if not text and not allow_empty:
            raise VisionBackendError(f"Model '{self.model}' returned an empty response.")
        return text

    async def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(f"{self.base_url}/api/generate", json=payload)
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                body = exc.response.text[:400]
                raise VisionBackendError(
                    f"Ollama rejected the request for model '{self.model}' "
                    f"({exc.response.status_code}): {body}") from exc
            except httpx.HTTPError as exc:
                raise VisionBackendError(
                    f"Could not reach Ollama at {self.base_url}: {exc}. "
                    "Is the Ollama daemon running?") from exc
            return response.json()

    async def probe(self, expect_images: bool) -> VisionCapability:
        """Check the model exists locally and whether it accepts images."""
        async with httpx.AsyncClient(timeout=20.0) as client:
            try:
                response = await client.post(f"{self.base_url}/api/show",
                                             json={"model": self.model})
            except httpx.HTTPError as exc:
                return VisionCapability(self.model, False, False,
                                        f"Ollama unreachable at {self.base_url}: {exc}")
            if response.status_code == 404:
                return VisionCapability(
                    self.model, False, False,
                    f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
            if response.status_code >= 400:
                return VisionCapability(self.model, False, False,
                                        f"Ollama error {response.status_code}")
            data = response.json()

        capabilities = [str(c).lower() for c in (data.get("capabilities") or [])]
        if capabilities:
            supports = "vision" in capabilities
        else:
            name = self.model.lower()
            supports = any(family in name for family in _KNOWN_VISION_FAMILIES)
        detail = "" if supports or not expect_images else (
            f"Model '{self.model}' cannot process images. Pull a vision model, "
            f"e.g. `ollama pull moondream`, and set VISION_IMAGE_MODEL.")
        return VisionCapability(self.model, True, supports, detail)


