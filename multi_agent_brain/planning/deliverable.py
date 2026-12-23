"""What a task produces, read from its grammar rather than its vocabulary.

Keyword scoring asks "which agent's words appear in this sentence?" and that
question has no good answer for the two tasks that broke the brain:

    "Generate code explaining object-oriented principles in Python"
    "Generate documentation for the Python code"

Both contain *code*, *Python* and an explaining word. Counted, they look alike;
the old scorer sent the first to the writer and the second to the coder.

Read as sentences, they are not alike at all. The thing a task produces is the
object of its leading verb -- the noun phrase right after "generate", before
the first word that starts a modifier ("explaining", "for", "about", "that").
For the first task that phrase is *code*; for the second it is
*documentation*. Everything after the boundary is the subject matter, and the
subject matter of a document can perfectly well be code.

This module answers one narrow question -- is the deliverable code, a
document, or something else -- and answers ``None`` when the sentence does not
say. The doctor only acts on a confident answer that contradicts the planner,
so an unclear sentence costs nothing.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

CODE = "code"
DOCUMENT = "document"

#: Verbs that open an instruction. The deliverable is what follows them.
_LEAD_VERBS = (
    "write", "create", "build", "implement", "develop", "generate", "produce",
    "make", "prepare", "draft", "compose", "code", "program", "design",
    "construct", "author", "craft", "put together", "provide", "give",
    "add", "fix", "debug", "refactor", "rewrite", "complete", "deliver",
    "output", "return", "convert", "export", "save", "format", "compile",
    "render", "turn", "translate", "port", "migrate", "transform",
)

#: Verbs that change something from one form to another. Followed by a
#: programming language ("into Java") the result is code; followed by a file
#: format ("into a PDF") it is the same document saved differently.
_CONVERSION_VERBS = re.compile(
    r"^\s*(?:please\s+|now\s+|then\s+|also\s+)*(?:convert|translate|port|rewrite|"
    r"migrate|transform|turn|re-?implement|re-?write)\b", re.I)

#: Words that end the deliverable's noun phrase. What comes after describes
#: it -- its subject, its purpose, its audience -- and must not be read as the
#: deliverable itself. "documentation *for the Python code*" is documentation.
_BOUNDARIES = (
    "for", "of", "about", "on", "that", "which", "who", "to", "with", "from",
    "using", "explaining", "describing", "demonstrating", "showing",
    "illustrating", "covering", "detailing", "outlining", "summarising",
    "summarizing", "teaching", "comparing", "where", "when", "so", "and",
    "&", ",", ";", ":", "in order", "based", "by", "as", "into", "then",
    "including", "containing", "how", "what", "why", "while", "regarding",
    "around", "within", "at", "via",
)

#: Head nouns of a code deliverable.
_CODE_NOUNS = (
    "code", "program", "programme", "programs", "script", "scripts",
    "function", "functions", "class", "classes", "module", "modules",
    "app", "application", "api", "implementation", "algorithm", "bot",
    "cli", "snippet", "snippets", "library", "package", "game", "simulator",
    "simulation", "unit tests", "test suite", "tests", "solver", "parser",
    "scraper", "crawler", "calculator", "server", "endpoint", "regex",
    "notebook", "codebase", "source",
)

#: Head nouns of a document deliverable.
_DOC_NOUNS = (
    "documentation", "docs", "document", "documents", "report", "reports",
    "article", "essay", "blog", "post", "guide", "tutorial", "explanation",
    "explanations", "summary", "summaries", "overview", "notes", "readme",
    "manual", "email", "e-mail", "letter", "memo", "pdf", "docx",
    "word document", "write-up", "writeup", "proposal", "description",
    "chapter", "lesson", "handbook", "brief", "newsletter", "cover letter",
    "white paper", "whitepaper", "story", "speech", "outline", "faq",
    "cheat sheet", "cheatsheet", "presentation", "markdown", "file",
)

#: Nouns that name a container rather than a kind of content. They count as a
#: document only when nothing more specific is in the phrase.
_CONTAINER_NOUNS = ("file", "document", "documents", "markdown")

#: Formats a document can be saved as. A deliverable phrase whose head is one
#: of these, with nothing else in it, is a request to save something -- not to
#: write anything new.
_FORMAT_HEADS = ("pdf", "docx", "word document", "word file", "doc",
                 "excel", "xlsx", "spreadsheet", "markdown", "md", "html",
                 "text file", "txt", "file", "document")


def _words(pattern_words: Sequence[str]) -> "re.Pattern":
    escaped = sorted((re.escape(w) for w in pattern_words), key=len,
                     reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


_LEAD_RE = re.compile(
    r"^\s*(?:please\s+|now\s+|then\s+|finally\s+|first\s+|also\s+)*(?:"
    + "|".join(sorted((re.escape(v) for v in _LEAD_VERBS), key=len,
                      reverse=True))
    + r")\b", re.IGNORECASE)
_BOUNDARY_RE = re.compile(
    r"(?:\s|^)(?:" + "|".join(sorted((re.escape(b) for b in _BOUNDARIES),
                                     key=len, reverse=True))
    + r")(?=\s|$)|[,;:&.()]", re.IGNORECASE)
_CODE_RE = _words(_CODE_NOUNS)
_DOC_RE = _words(_DOC_NOUNS)


def deliverable_phrase(instruction: str) -> Optional[str]:
    """The noun phrase after the leading verb, up to the first modifier.

    ``None`` when the instruction does not open with a verb this module knows,
    which is the honest answer for "Explain how TCP works" or "Should we use
    Postgres?" -- they do not name a deliverable, so nothing is read into them.
    """
    text = (instruction or "").strip()
    match = _LEAD_RE.match(text)
    if not match:
        return None
    rest = text[match.end():]
    cut = _BOUNDARY_RE.search(rest)
    phrase = rest[:cut.start()] if cut else rest
    phrase = phrase.strip()
    return phrase or None


def converts_to_language(instruction: str) -> bool:
    """Whether the instruction converts something into a programming language.

    "Convert it into Java", "Port the script to C++", "Rewrite the Python
    class in JavaScript". The deliverable phrase of these is often just "it",
    which says nothing; the language at the end says everything.
    """
    from ..utils.languages import conversion_target
    text = instruction or ""
    return bool(_CONVERSION_VERBS.match(text) and conversion_target(text))


def classify(instruction: str) -> Optional[str]:
    """``CODE``, ``DOCUMENT`` or ``None`` for what this instruction produces."""
    if converts_to_language(instruction):
        return CODE
    phrase = deliverable_phrase(instruction)
    if not phrase:
        return None
    code = _CODE_RE.search(phrase)
    doc = _DOC_RE.search(phrase)
    if code and doc and doc.group(0).lower() in _CONTAINER_NOUNS:
        # "a Python script file": "file" names the container, not the kind of
        # thing in it, so the real noun decides.
        doc = None
    if code and not doc:
        return CODE
    if doc and not code:
        return DOCUMENT
    if code and doc:
        # "a Python script file", "a code document": the head noun is the last
        # one in the phrase, which is how English builds compound nouns.
        return CODE if code.start() > doc.start() else DOCUMENT
    return None


def is_save_only(instruction: str) -> bool:
    """Whether the task only saves or converts a document that exists already.

    "Generate a PDF from the documentation", "Convert the report to Word",
    "Save the document as a PDF". The old brain made these separate tasks, and
    each one ran the writing agent a second time over its own output. The
    writing task saves its own file, so a task like this is merged away.

    A task that also says what to *write* is not save-only: "Write a report on
    batteries and save it as a PDF" produces content.
    """
    text = (instruction or "").strip().lower()
    if not text:
        return False
    # "Convert the Python program into Java" converts *code*: the result is a
    # new program, not the same document in another format. Merging it into
    # the writer, as the old rule did, left the request with no program.
    if classify(instruction) == CODE:
        return False
    if re.match(r"^\s*(?:convert|export|save|format|render|compile|turn)\b",
                text):
        return True
    phrase = deliverable_phrase(text)
    if not phrase:
        return False
    head = re.sub(r"^(?:an?|the|one|single|final|nicely formatted|formatted|"
                  r"professional|professionally formatted|clean)\s+", "",
                  phrase.strip())
    head = re.sub(r"\s+(?:version|copy|file|output)$", "", head)
    if head not in _FORMAT_HEADS:
        return False
    # "Generate a PDF from/of/containing the documentation" -- the content
    # comes from somewhere else.
    return bool(re.search(r"\b(?:from|of|containing|with|out of|using)\b\s+"
                          r"(?:the|this|that|it|its|t\d)", text))


def mentions_file(text: str) -> bool:
    """Whether the text names a file the user provided."""
    return bool(re.search(
        r"\b[\w.-]+\.(?:csv|tsv|xlsx|xls|json|jsonl|parquet|pdf|docx|doc|pptx|"
        r"txt|md|png|jpe?g|gif|bmp|tiff?|webp|zip|tar|gz)\b",
        text or "", re.IGNORECASE)) or bool(re.search(
            r"\b(?:uploaded|attached|provided)\s+(?:\w+\s+)?\w+",
            text or "", re.IGNORECASE)) or bool(re.search(
            r"\b(?:this|the|my)\s+(?:file|dataset|data set|"
            r"spreadsheet|csv|excel|pdf|document|image|photo|picture|"
            r"screenshot|scan|invoice|receipt)\b", text or "", re.IGNORECASE))


#: Clause separators for reading a goal as a list of requests.
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:&|;|\band also\b|\balso\b|\bthen\b|\band then\b|\bafter that\b|"
    r"\bfinally\b|,\s*and\b|\band\b(?=\s+(?:also\s+)?(?:write|create|build|"
    r"implement|generate|produce|make|prepare|draft|give|save|export|"
    r"convert|document|explain|summari[sz]e|research|find|search|analy[sz]e|"
    r"compare|recommend|calculate|compute|draw|plot|chart|list|send|put)\b))\s*",
    re.IGNORECASE)


def clauses(goal: str) -> List[str]:
    """A goal split into the separate things it asks for."""
    parts = [p.strip(" .,") for p in _CLAUSE_SPLIT.split(goal or "")]
    return [p for p in parts if p and len(p.split()) >= 2]


def classify_goal(goal: str) -> Tuple[bool, bool]:
    """(asks for code, asks for a document) across every clause of a goal."""
    wants_code = wants_doc = False
    for clause in clauses(goal) or [goal]:
        kind = classify(clause)
        wants_code |= kind == CODE
        wants_doc |= kind == DOCUMENT or is_save_only(clause)
    return wants_code, wants_doc


def document_formats(goal: str) -> List[str]:
    """File formats the goal asks to receive *as documents*.

    "Write a Python script that generates a PDF invoice" names a PDF, but the
    PDF is what the script makes, not what the person is handed: they asked for
    the script. Counting that format added a writing task that produced a
    document about invoices. So a format only counts when it appears in a
    clause whose deliverable is not code -- "generate a pdf", "save it as a
    Word document", "give me a summary report as a PDF".
    """
    from ..agents.deliverables import formats_wanted

    parts = clauses(goal)
    found: List[str] = []
    for clause in parts or [goal or ""]:
        if classify(clause) == CODE:
            continue
        for fmt in formats_wanted(clause):
            if fmt not in found:
                found.append(fmt)
    return found
