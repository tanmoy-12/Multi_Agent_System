# multi_agent_brain/tools/_markdown.py
"""A small markdown block parser, shared by the export renderers.

Only what the agents actually emit is supported: headings, paragraphs, bullet and
numbered lists, fenced code, block quotes, tables and horizontal rules. A full
CommonMark implementation would be a dependency; this is about ninety lines and
covers the writing agent's output, which is the document being exported.

Two details are deliberate and were both learned the hard way in the dashboard's
renderer:

* Line endings are normalised first. A document written on Windows arrives with
  CRLF, and a trailing ``\\r`` quietly breaks patterns anchored with ``$``.
* Every branch advances the index. A line that no branch claims is taken as a
  paragraph rather than left to spin forever.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

_BOLD = re.compile(r'(^|[\s(\[{])\*\*([^*\n]+)\*\*(?=[\s).,;:!?\]}]|$)')
_ITALIC = re.compile(r'(^|[\s(\[{])\*([^*\n]+)\*(?=[\s).,;:!?\]}]|$)')
_CODE = re.compile(r'`([^`]+)`')
_LINK = re.compile(r'\[([^\]]+)\]\((https?://[^\s)]+)\)')
_RULE = re.compile(r'^\s*(-{3,}|_{3,}|\*{3,})\s*$')
_HEADING = re.compile(r'^\s*(#{1,6})\s+(.*)$')
_BULLET = re.compile(r'^(\s*)([-*+])\s+(.*)$')
_ORDERED = re.compile(r'^(\s*)(\d+)[.)]\s+(.*)$')
_QUOTE = re.compile(r'^\s*>\s?(.*)$')
_FENCE = re.compile(r'^\s*```(.*)$')


@dataclass
class Block:
    """One parsed block. ``kind`` decides which of the fields carry meaning."""
    kind: str                       # heading|paragraph|bullets|ordered|code|quote|table|rule
    text: str = ""
    level: int = 0                  # heading depth
    items: List[str] = field(default_factory=list)
    header: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    language: str = ""


def strip_inline(text: str) -> str:
    """Drop inline markup, keeping the words.

    Bold and italic use CommonMark's left-flanking rule, so ``x**3 + 2*x`` keeps its
    exponents instead of being read as emphasis and silently losing them -- which is
    exactly what a naive pattern does to the reasoning agent's answers.
    """
    text = _LINK.sub(r'\1 (\2)', text)
    text = _CODE.sub(r'\1', text)
    text = _BOLD.sub(r'\1\2', text)
    text = _ITALIC.sub(r'\1\2', text)
    return text


def _cells(line: str) -> List[str]:
    return [c.strip() for c in line.strip().strip('|').split('|')]


def _is_table_rule(line: str) -> bool:
    return bool(line) and '-' in line and re.fullmatch(r'[\s:|-]+', line.strip()) is not None


def parse(markdown: str) -> List[Block]:
    lines = (markdown or "").replace('\r\n', '\n').replace('\r', '\n').split('\n')
    blocks: List[Block] = []
    i = 0

    while i < len(lines):
        line = lines[i]

        if not line.strip():
            i += 1
            continue

        fence = _FENCE.match(line)
        if fence:
            language = fence.group(1).strip()
            i += 1
            body: List[str] = []
            while i < len(lines) and not _FENCE.match(lines[i]):
                body.append(lines[i])
                i += 1
            i += 1  # closing fence, or end of document
            blocks.append(Block("code", text='\n'.join(body), language=language))
            continue

        if _RULE.match(line):
            blocks.append(Block("rule"))
            i += 1
            continue

        heading = _HEADING.match(line)
        if heading:
            blocks.append(Block("heading", text=strip_inline(heading.group(2).strip()),
                                level=len(heading.group(1))))
            i += 1
            continue

        if '|' in line and i + 1 < len(lines) and _is_table_rule(lines[i + 1]):
            header = _cells(line)
            i += 2
            rows: List[List[str]] = []
            while i < len(lines) and '|' in lines[i] and lines[i].strip():
                rows.append([strip_inline(c) for c in _cells(lines[i])])
                i += 1
            blocks.append(Block("table", header=[strip_inline(h) for h in header],
                                rows=rows))
            continue

        if _QUOTE.match(line):
            body = []
            while i < len(lines) and _QUOTE.match(lines[i]):
                body.append(_QUOTE.match(lines[i]).group(1))
                i += 1
            blocks.append(Block("quote", text=strip_inline(' '.join(body).strip())))
            continue

        for pattern, kind in ((_BULLET, "bullets"), (_ORDERED, "ordered")):
            if pattern.match(line):
                items: List[str] = []
                while i < len(lines) and pattern.match(lines[i]):
                    items.append(strip_inline(pattern.match(lines[i]).group(3).strip()))
                    i += 1
                blocks.append(Block(kind, items=items))
                break
        else:
            body = []
            while (i < len(lines) and lines[i].strip()
                   and not _HEADING.match(lines[i]) and not _FENCE.match(lines[i])
                   and not _RULE.match(lines[i]) and not _QUOTE.match(lines[i])
                   and not _BULLET.match(lines[i]) and not _ORDERED.match(lines[i])):
                body.append(lines[i].strip())
                i += 1
            if not body:            # guaranteed progress; see the module docstring
                body = [lines[i].strip()]
                i += 1
            blocks.append(Block("paragraph", text=strip_inline(' '.join(body))))

    return blocks


def first_heading(blocks: List[Block]) -> Optional[str]:
    for block in blocks:
        if block.kind == "heading":
            return block.text
    return None
