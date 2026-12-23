"""Provider-neutral document model shared by every extractor and the chunker.

Extraction is deliberately separated from interpretation. Anything that can be read
deterministically from a file (a PDF text layer, DOCX paragraph runs, spreadsheet cells)
is read here, and the language model never sees the raw file. That is the single biggest
lever against hallucination: the model only ever reasons over text we actually extracted,
and every piece of that text keeps the provenance needed to cite it.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BlockKind(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    LIST_ITEM = "list_item"
    CAPTION = "caption"
    # Text produced by a vision model from pixels rather than read from a text layer.
    OCR = "ocr"
    NOTES = "notes"


class Block(BaseModel):
    """A contiguous run of text with a known origin inside the document."""
    kind: BlockKind = BlockKind.PARAGRAPH
    text: str
    # Heading depth (1 = top level); None for non-headings.
    level: Optional[int] = None
    # Section path this block sits under, e.g. ["Methods", "Sampling"].
    section_path: List[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.text.strip()


class Page(BaseModel):
    """One addressable unit of a document.

    'Page' is the citation unit and means the most natural one per format: a PDF page, a
    slide, a worksheet, or the whole file for formats with no pagination at all.
    """
    number: int
    label: str = ""
    blocks: List[Block] = Field(default_factory=list)
    # True when text came from a real text layer rather than a vision model.
    has_text_layer: bool = True
    # Set when a page carries pixels we may need to send to a vision model.
    needs_ocr: bool = False
    width: Optional[float] = None
    height: Optional[float] = None

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks if b.text.strip())

    @property
    def char_count(self) -> int:
        return len(self.text)


class Document(BaseModel):
    """A fully extracted document, ready for chunking."""
    path: str
    filename: str
    doc_type: str
    pages: List[Page] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # Non-fatal extraction problems the caller must be able to surface to the user,
    # e.g. "pages 13-40 skipped (page cap)" or "3 pages have no text layer".
    warnings: List[str] = Field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def char_count(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def pages_needing_ocr(self) -> List[int]:
        return [p.number for p in self.pages if p.needs_ocr]

    def summary(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "doc_type": self.doc_type,
            "pages": self.page_count,
            "characters": self.char_count,
            "pages_needing_ocr": self.pages_needing_ocr,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        }


class ExtractionError(Exception):
    """Raised when a file cannot be read at all.

    Distinct from a Document carrying warnings: an error means there is nothing to
    reason over, which must never be reported to the user as an empty answer.
    """

    def __init__(self, message: str, *, reason: str = "UNREADABLE"):
        super().__init__(message)
        self.reason = reason
