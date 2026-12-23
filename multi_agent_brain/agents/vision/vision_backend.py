"""Local Ollama access for this agent: text generation and image understanding.

A separate client from ``llm/ollama.py`` on purpose. That provider hardcodes
``format: "json"`` on every request, which is right for the coding agent but destroys an
OCR transcription, so this client controls the format per call and adds the ``images``
field the vision endpoint needs.

Nothing here talks to a remote service: every call goes to the local Ollama daemon.
"""
from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ...config import settings
from ...llm.ollama_client import (
    OllamaClient, VisionBackendError, VisionCapability,
)

logger = logging.getLogger(__name__)

__all__ = ["OllamaClient", "VisionBackendError", "VisionCapability",
           "VisionReader", "normalize_image", "is_degenerate"]


def normalize_image(raw: bytes, max_dimension: int = 1400) -> bytes:
    """Decode, EXIF-rotate and downscale an image to a model-friendly JPEG.

    Oversized images waste context and are often silently rejected; EXIF rotation matters
    because a sideways page transcribes as gibberish.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise VisionBackendError("Pillow is required for image input.") from exc

    try:
        with Image.open(io.BytesIO(raw)) as source:
            image = ImageOps.exif_transpose(source)
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            image.thumbnail((max_dimension, max_dimension))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=88, optimize=True)
            return buffer.getvalue()
    except VisionBackendError:
        raise
    except Exception as exc:
        raise VisionBackendError(f"Could not decode the image: {exc}") from exc


def is_degenerate(text: str, min_words: int = 24) -> bool:
    """Detect a small model stuck in a repetition loop.

    Local VLMs given a hard image sometimes emit one phrase hundreds of times
    ("Invoice number: Invoice number: ..."). The output is worthless but non-empty, so it
    passes every other check and would be indexed and quoted as if it were document text.
    """
    words = (text or "").split()
    if len(words) < min_words:
        return False
    for size in (2, 3, 4):
        grams = [" ".join(words[i:i + size]) for i in range(len(words) - size + 1)]
        if not grams:
            continue
        counts: Dict[str, int] = {}
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1
        top, hits = max(counts.items(), key=lambda kv: kv[1])
        if hits >= 6 and (hits * size) / len(words) > 0.35:
            logger.warning("[VISION] degenerate repetition detected: %r x%d", top, hits)
            return True
    return False


class VisionReader:
    """Turns pixels into text using the local vision model.

    Used only where no text layer exists: image files and scanned PDF pages. Its output is
    tagged as OCR-derived all the way through to the answer, because transcription from a
    small local model is materially less reliable than a real text layer.
    """

    # Small local vision models are brittle about prompt length. Measured against
    # moondream: the long multi-clause transcription instruction below's predecessor
    # produced an empty completion (one token, immediately EOS), while a short question
    # produced a usable reading of the same image. So the prompts are kept terse and
    # tried from most to least specific until one yields output.
    TRANSCRIBE_PROMPTS = (
        "What text do you see in this image? Write it out exactly.",
        "Read the text in this image.",
        "Transcribe the text.",
    )

    DESCRIBE_PROMPTS = (
        "Describe this image, including any text in it.",
        "Describe this image.",
    )

    def __init__(self, client: OllamaClient, max_dimension: int = 1400):
        self.client = client
        self.max_dimension = max_dimension

    async def transcribe(self, image_bytes: bytes) -> str:
        text = await self._run(self.TRANSCRIBE_PROMPTS, image_bytes)
        if text.strip().upper().startswith("NO_TEXT_VISIBLE"):
            return ""
        return text

    async def describe(self, image_bytes: bytes, instruction: Optional[str] = None) -> str:
        prompts = list(self.DESCRIBE_PROMPTS)
        if instruction and instruction.strip():
            # The targeted variant goes first, with the plain ones kept as fallbacks: a
            # small model that cannot handle the longer form still returns something.
            focused = f"{prompts[0]} Focus on: {instruction.strip()[:160]}"
            prompts.insert(0, focused)
        return await self._run(tuple(prompts), image_bytes)

    async def _run(self, prompts: tuple, image_bytes: bytes) -> str:
        """Try each prompt until the model returns something.

        An empty completion is not an error here: it usually means the prompt was too
        long or too abstract for the model, which the next, simpler prompt may fix.
        """
        normalized = normalize_image(image_bytes, self.max_dimension)
        last_error: Optional[Exception] = None
        for index, prompt in enumerate(prompts):
            try:
                text = await self.client.generate(
                    prompt, images=[normalized],
                    max_tokens=settings.VISION_OCR_MAX_TOKENS,
                    allow_empty=True)
            except VisionBackendError as exc:
                last_error = exc
                continue
            if text.strip() and not is_degenerate(text):
                if index:
                    logger.info("[VISION] prompt variant %d produced output for %s",
                                index + 1, self.client.model)
                return text.strip()
            if text.strip():
                # Non-empty but degenerate: the model engaged with the image and failed.
                # A shorter prompt will not fix that, so stop instead of burning another
                # full generation per variant.
                raise VisionBackendError(
                    f"Model '{self.client.model}' produced repetitive, unusable output "
                    "for this image.")
        if last_error is not None:
            raise last_error
        raise VisionBackendError(
            f"Model '{self.client.model}' returned no text for this image after "
            f"{len(prompts)} prompt variant(s). It may be unable to read this content.")
