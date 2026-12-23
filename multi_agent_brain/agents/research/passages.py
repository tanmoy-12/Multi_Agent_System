"""Turning sources into retrievable, citable passages.

Feeding whole pages to an 8k-context local model does not work: three articles overflow
it, and the model answers from whichever fragment survived truncation. So each source's
text is split into passages, the passages are ranked against the question, and only the
best ones reach the prompt.

Passages reuse the ``Chunk`` type the vision agent already defines, which buys the
hybrid dense+BM25 retriever unchanged. The fields are reinterpreted, not abused:

* ``pages`` holds the **source number** -- the ``[3]`` a reader sees in the report;
* ``section_path`` holds the source title, so the retriever indexes it as context;
* ``source_file`` holds the URL.

That mapping is the whole reason a citation can be checked: every passage knows exactly
which source it came from, and the verifier refuses any quote that is not in one.
"""
from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Sequence

from ..vision.chunker import Chunk, estimate_tokens
from .sources import Source

#: Target passage size. Smaller than the vision agent's document chunks on purpose:
#: web prose is less structured, and a tight passage makes a verified quote precise.
DEFAULT_TARGET_TOKENS = 260
DEFAULT_OVERLAP_TOKENS = 50
MIN_PASSAGE_TOKENS = 20

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_BLANK_LINE = re.compile(r"\n\s*\n")

#: Lines that are navigation residue rather than content. Even with structural tags
#: dropped, sites emit these as bare paragraphs.
_BOILERPLATE = re.compile(
    r"^(?:accept(?:\s+all)?\s+cookies?|cookie\s+(?:policy|settings|preferences)"
    r"|subscribe(?:\s+now)?|sign\s+(?:in|up)|log\s+in|advertisement"
    r"|share\s+this|follow\s+us|related\s+(?:articles|stories|posts)"
    r"|read\s+more|skip\s+to\s+(?:main\s+)?content|menu|search|home"
    r"|all\s+rights\s+reserved|privacy\s+policy|terms\s+of\s+(?:use|service))"
    r"[\s.:!]*$",
    re.IGNORECASE)


def clean_text(text: str) -> str:
    """Drop boilerplate lines and collapse whitespace, keeping wording verbatim.

    Nothing here rewrites a sentence. A quote must match the source exactly for the
    verifier to accept it, so cleaning may only remove whole lines and extra spaces.
    """
    kept: List[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if _BOILERPLATE.match(stripped):
            continue
        # A very short line with no sentence punctuation is almost always a menu item.
        if len(stripped) < 3:
            continue
        kept.append(re.sub(r"[ \t]{2,}", " ", stripped))
    joined = "\n".join(kept)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _split_paragraph(paragraph: str, target: int) -> List[str]:
    """Split one over-long paragraph on sentence boundaries, then hard if needed."""
    if estimate_tokens(paragraph) <= target:
        return [paragraph]
    pieces: List[str] = []
    current: List[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        candidate = current + [sentence]
        if current and estimate_tokens(" ".join(candidate)) > target:
            pieces.append(" ".join(current).strip())
            current = [sentence]
        else:
            current = candidate
    if current:
        pieces.append(" ".join(current).strip())

    # A single sentence longer than the target (tables, run-on PDF text) still has to
    # be cut; done on words so no character is lost or duplicated.
    final: List[str] = []
    for piece in pieces:
        if estimate_tokens(piece) <= target * 1.6:
            final.append(piece)
            continue
        words = piece.split()
        step = max(40, int(target / 1.35))
        final.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    return [p for p in final if p.strip()]


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    """The last few sentences of a passage, repeated at the start of the next.

    Overlap exists so a fact stated across a paragraph break is retrievable from either
    side. It is capped at half the passage so two neighbours never become near-copies.
    """
    if overlap_tokens <= 0:
        return ""
    sentences = _SENTENCE_END.split(text)
    tail: List[str] = []
    for sentence in reversed(sentences):
        tail.insert(0, sentence)
        if estimate_tokens(" ".join(tail)) >= overlap_tokens:
            break
    joined = " ".join(tail).strip()
    return joined if len(joined) < len(text) else ""


def source_to_passages(source: Source, source_number: int, *,
                       target_tokens: int = DEFAULT_TARGET_TOKENS,
                       overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
                       max_passages: int = 40) -> List[Chunk]:
    """Split one source's best available text into citable passages."""
    text = clean_text(source.evidence_text)
    if not text:
        return []

    paragraphs = [p.strip() for p in _BLANK_LINE.split(text) if p.strip()]
    units: List[str] = []
    for paragraph in paragraphs:
        units.extend(_split_paragraph(paragraph, target_tokens))

    passages: List[str] = []
    buffer: List[str] = []
    for unit in units:
        candidate = buffer + [unit]
        if buffer and estimate_tokens("\n".join(candidate)) > target_tokens:
            body = "\n".join(buffer).strip()
            passages.append(body)
            carry = _overlap_tail(body, overlap_tokens)
            buffer = ([carry, unit] if carry else [unit])
        else:
            buffer = candidate
    if buffer:
        passages.append("\n".join(buffer).strip())

    # Merge a trailing runt into its predecessor: a 15-token passage retrieves on noise
    # and gives the model a fragment too small to quote from.
    if len(passages) > 1 and estimate_tokens(passages[-1]) < MIN_PASSAGE_TOKENS:
        passages[-2] = (passages[-2] + "\n" + passages[-1]).strip()
        passages.pop()

    chunks: List[Chunk] = []
    for ordinal, body in enumerate(passages[:max_passages]):
        if not body.strip():
            continue
        digest = hashlib.sha1(
            f"{source_number}:{ordinal}:{body[:200]}".encode("utf-8")).hexdigest()[:12]
        chunks.append(Chunk(
            chunk_id=f"s{source_number}-p{ordinal}-{digest}",
            ordinal=ordinal,
            text=body,
            pages=[source_number],
            page_labels=[f"source {source_number}"],
            section_path=[source.title[:160]] if source.title else [],
            kinds=[source.text_origin],
            token_estimate=estimate_tokens(body),
            source_file=source.final_url or source.url,
            from_ocr=False,
        ))
    return chunks


def build_passages(sources: Sequence[Source], **kwargs) -> List[Chunk]:
    """Passages for every source, numbered from 1 in the order given.

    The numbering is the citation numbering. It is fixed here and must not change
    afterwards, or a report's ``[2]`` would point at a different page than the one the
    verifier checked.
    """
    passages: List[Chunk] = []
    for number, source in enumerate(sources, start=1):
        passages.extend(source_to_passages(source, number, **kwargs))
    return passages


def source_number_of(chunk: Chunk) -> Optional[int]:
    return chunk.pages[0] if chunk.pages else None


def passages_by_source(passages: Sequence[Chunk]) -> Dict[int, List[Chunk]]:
    grouped: Dict[int, List[Chunk]] = {}
    for passage in passages:
        number = source_number_of(passage)
        if number is not None:
            grouped.setdefault(number, []).append(passage)
    return grouped
