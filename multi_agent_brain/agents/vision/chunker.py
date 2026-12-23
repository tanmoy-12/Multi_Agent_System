"""Structure-aware chunking.

Retrieval quality is decided here. Three properties matter more than chunk size:

1. **Provenance.** Every chunk records the pages and section it came from, so an answer
   can be cited and a citation can be checked.
2. **Verbatim text.** A chunk's ``text`` is exactly what the document said. Heading
   context is kept in a separate field and prepended only when building the prompt, so a
   model quote can always be verified against the real document text.
3. **Self-containment.** Headings travel with the content beneath them and table rows are
   never split away from their header row, because a row retrieved without its header is
   unreadable and invites the model to guess what a column means.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from pydantic import BaseModel, Field

from .document import Block, BlockKind, Document, Page


@dataclass
class ChunkConfig:
    target_tokens: int = 320
    overlap_tokens: int = 60
    # Chunks shorter than this get merged forward rather than retrieved on their own.
    min_tokens: int = 24
    # A single block longer than this is split internally.
    hard_max_tokens: int = 700


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate.

    Deliberately conservative (over- rather than under-estimates) so prompt assembly does
    not overflow the model's context on text-dense documents.
    """
    if not text:
        return 0
    words = len(text.split())
    return max(int(words * 1.35) + 1, len(text) // 3)


class Chunk(BaseModel):
    chunk_id: str
    ordinal: int
    text: str
    # Pages this chunk draws from, in order. Used for citations.
    pages: List[int] = Field(default_factory=list)
    page_labels: List[str] = Field(default_factory=list)
    section_path: List[str] = Field(default_factory=list)
    kinds: List[str] = Field(default_factory=list)
    token_estimate: int = 0
    source_file: str = ""
    # True when the text came from a vision model rather than a text layer, which the
    # answer prompt surfaces so OCR-derived claims can be weighted accordingly.
    from_ocr: bool = False

    @property
    def context_header(self) -> str:
        parts: List[str] = []
        if self.pages:
            label = self.page_labels[0] if self.page_labels else f"page {self.pages[0]}"
            if len(self.pages) > 1:
                label = f"pages {self.pages[0]}-{self.pages[-1]}"
            parts.append(label)
        if self.section_path:
            parts.append(" > ".join(self.section_path))
        return " | ".join(parts)

    def citation(self) -> str:
        if not self.pages:
            return self.source_file or "document"
        if len(self.pages) == 1:
            return f"p.{self.pages[0]}"
        return f"pp.{self.pages[0]}-{self.pages[-1]}"


@dataclass
class _Pending:
    """A chunk under construction."""
    texts: List[str] = field(default_factory=list)
    pages: List[int] = field(default_factory=list)
    page_labels: List[str] = field(default_factory=list)
    kinds: List[str] = field(default_factory=list)
    section_path: List[str] = field(default_factory=list)
    tokens: int = 0
    from_ocr: bool = False

    def is_empty(self) -> bool:
        return not self.texts

    def text(self) -> str:
        return "\n".join(self.texts).strip()


class DocumentChunker:
    def __init__(self, config: Optional[ChunkConfig] = None):
        self.config = config or ChunkConfig()

    def chunk(self, document: Document) -> List[Chunk]:
        chunks: List[Chunk] = []
        pending = _Pending()
        ordinal = 0

        def flush():
            nonlocal pending, ordinal
            if pending.is_empty():
                return
            text = pending.text()
            if not text:
                pending = _Pending()
                return
            chunk = Chunk(
                chunk_id=self._chunk_id(document, ordinal, text),
                ordinal=ordinal,
                text=text,
                pages=sorted(set(pending.pages)),
                page_labels=list(dict.fromkeys(pending.page_labels)),
                section_path=list(pending.section_path),
                kinds=list(dict.fromkeys(pending.kinds)),
                token_estimate=pending.tokens,
                source_file=document.filename,
                from_ocr=pending.from_ocr,
            )
            chunks.append(chunk)
            ordinal += 1
            carry = self._overlap_text(text)
            pending = _Pending(
                texts=[carry] if carry else [],
                pages=list(chunk.pages[-1:]),
                page_labels=list(chunk.page_labels[-1:]),
                kinds=[],
                section_path=list(chunk.section_path),
                tokens=estimate_tokens(carry) if carry else 0,
                from_ocr=chunk.from_ocr,
            )

        for page in document.pages:
            section_path: List[str] = []
            for block in page.blocks:
                if block.is_empty():
                    continue

                if block.kind == BlockKind.HEADING:
                    # A heading starts a new region; keeping it with the text that
                    # follows is what makes a retrieved chunk interpretable.
                    flush()
                    level = block.level or 1
                    section_path = section_path[: max(0, level - 1)]
                    section_path.append(block.text.strip())
                    pending.section_path = list(section_path)

                effective_section = (block.section_path or section_path or
                                     pending.section_path)
                for piece in self._split_block(block):
                    piece_tokens = estimate_tokens(piece)
                    if (pending.tokens + piece_tokens > self.config.target_tokens
                            and pending.tokens >= self.config.min_tokens):
                        flush()
                    if not pending.section_path:
                        pending.section_path = list(effective_section)
                    pending.texts.append(piece)
                    pending.tokens += piece_tokens
                    pending.pages.append(page.number)
                    pending.page_labels.append(page.label or f"page {page.number}")
                    pending.kinds.append(block.kind.value)
                    if block.kind == BlockKind.OCR or not page.has_text_layer:
                        pending.from_ocr = True

            # Flush at page boundaries for paginated formats so a citation points at one
            # page. Single-page formats (Word, text) keep packing across their sections.
            if document.page_count > 1:
                flush()

        flush()
        return self._merge_runts(chunks)

    def _split_block(self, block: Block) -> List[str]:
        """Split one oversized block, respecting its internal structure."""
        text = block.text.strip()
        if estimate_tokens(text) <= self.config.hard_max_tokens:
            return [text]

        if block.kind == BlockKind.TABLE:
            return self._split_table(text)

        sentences = _split_sentences(text)
        pieces: List[str] = []
        current: List[str] = []
        current_tokens = 0
        for sentence in sentences:
            sentence_tokens = estimate_tokens(sentence)
            if current and current_tokens + sentence_tokens > self.config.target_tokens:
                pieces.append(" ".join(current))
                current, current_tokens = [], 0
            current.append(sentence)
            current_tokens += sentence_tokens
        if current:
            pieces.append(" ".join(current))
        return pieces or [text]

    def _split_table(self, text: str) -> List[str]:
        """Split a table by rows, repeating the header in each piece."""
        lines = [line for line in text.split("\n") if line.strip()]
        if not lines:
            return [text]
        header = lines[0]
        header_tokens = estimate_tokens(header)
        pieces: List[str] = []
        current: List[str] = []
        current_tokens = header_tokens
        for line in lines[1:]:
            line_tokens = estimate_tokens(line)
            if current and current_tokens + line_tokens > self.config.target_tokens:
                pieces.append("\n".join([header] + current))
                current, current_tokens = [], header_tokens
            current.append(line)
            current_tokens += line_tokens
        if current:
            pieces.append("\n".join([header] + current))
        return pieces or [text]

    def _overlap_text(self, text: str) -> str:
        """Tail of a chunk, carried into the next one so answers spanning a boundary
        remain retrievable.

        The carry is capped at half the chunk, never the whole of it. Without that cap a
        chunk shorter than the overlap window is reproduced in full inside its successor,
        so the same sentences reach the model twice, burn context, and blur the page
        provenance of the chunk that copied them.
        """
        if self.config.overlap_tokens <= 0:
            return ""
        total = estimate_tokens(text)
        budget = min(self.config.overlap_tokens, max(0, total // 2))
        if budget <= 0:
            return ""
        sentences = _split_sentences(text)
        if len(sentences) < 2:
            return ""
        carried: List[str] = []
        tokens = 0
        for sentence in reversed(sentences[1:]):
            sentence_tokens = estimate_tokens(sentence)
            if carried and tokens + sentence_tokens > budget:
                break
            carried.insert(0, sentence)
            tokens += sentence_tokens
        carry = " ".join(carried).strip()
        return "" if carry == text.strip() else carry

    def _merge_runts(self, chunks: List[Chunk]) -> List[Chunk]:
        """Fold tiny trailing chunks into their predecessor.

        A two-word chunk matches almost any query weakly and crowds out real evidence.
        """
        if len(chunks) < 2:
            return chunks
        merged: List[Chunk] = []
        for chunk in chunks:
            if (merged and chunk.token_estimate < self.config.min_tokens
                    and merged[-1].token_estimate + chunk.token_estimate
                    <= self.config.hard_max_tokens):
                previous = merged[-1]
                # The successor opens with the predecessor's carried-over tail; joining
                # them verbatim would repeat it.
                addition = _drop_shared_overlap(previous.text, chunk.text)
                if not addition:
                    continue
                previous.text = f"{previous.text}\n{addition}".strip()
                previous.pages = sorted(set(previous.pages + chunk.pages))
                previous.page_labels = list(dict.fromkeys(previous.page_labels + chunk.page_labels))
                previous.kinds = list(dict.fromkeys(previous.kinds + chunk.kinds))
                previous.token_estimate = estimate_tokens(previous.text)
                previous.from_ocr = previous.from_ocr or chunk.from_ocr
                continue
            merged.append(chunk)
        for index, chunk in enumerate(merged):
            chunk.ordinal = index
        return merged

    @staticmethod
    def _chunk_id(document: Document, ordinal: int, text: str) -> str:
        digest = hashlib.sha1(
            f"{document.filename}:{ordinal}:{text[:160]}".encode("utf-8", "replace")
        ).hexdigest()[:10]
        return f"c{ordinal:04d}_{digest}"


def _drop_shared_overlap(previous: str, following: str) -> str:
    """Remove from `following` the longest suffix of `previous` it begins with."""
    a, b = previous.strip(), following.strip()
    if not a or not b:
        return b
    limit = min(len(a), len(b))
    for size in range(limit, 20, -1):
        if a[-size:] == b[:size]:
            return b[size:].strip()
    return b


_SENTENCE_RE = re.compile(r"(?<=[.!?:;])\s+(?=[A-Z0-9\"'(\[])|\n")


def _split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def chunk_document(document: Document, config: Optional[ChunkConfig] = None) -> List[Chunk]:
    return DocumentChunker(config).chunk(document)
