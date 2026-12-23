"""Turns what the person typed into a clear, complete request -- before planning.

Why this exists
---------------
People type the way they talk: *"convert it into Java and give me a proper
understanding of how we can do OOP in Java with a summary and conversion to
PDF"*. To a person who has just opened the attached PDF, "it" is obviously the
Python program in it. To a planner that has never seen the PDF, "it" is
nothing, and a 3B model handed nothing fills the gap with whatever it has
seen most recently -- in this system's case, the worked example in its own
prompt. The plan it made for that request was a Java *bank account*.

So the request is understood first, with the files' contents in view:

1. each uploaded file is summarised (what it is, what code or data it holds);
2. the request is rewritten as one instruction a stranger could carry out --
   "it" replaced by what it refers to, every requirement kept, nothing added;
3. the deliverables are listed, and the main one given a title.

The planner then plans the rewritten request, with the summaries beside it.

What keeps the rewrite honest
-----------------------------
A small model asked to *rephrase* will sometimes *change*: drop "as a PDF",
swap Java for Python, or helpfully add a Word document nobody asked for. Each
of those would quietly change what the person gets, so the rewrite is checked
against the original before it is used (:func:`check_rewrite`): it must keep
every programming language and every file format the person named, must not
add a format they did not, and must be a request rather than an answer. A
rewrite that fails is discarded and the person's own words are planned
instead -- never worse than before this step existed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils import languages
from .file_reader import FileDigest

logger = logging.getLogger(__name__)


UNDERSTAND_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        # Files first: the model summarises what it has read *before* it
        # rewrites the request, so the rewrite can refer to what is in them.
        "files": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"},
                               "summary": {"type": "string"}},
                "required": ["name", "summary"],
            },
        },
        "request": {"type": "string"},
        "deliverables": {"type": "array", "items": {"type": "string"},
                         "maxItems": 6},
        "title": {"type": "string"},
    },
    "required": ["files", "request", "deliverables", "title"],
}


_PROMPT = """You prepare requests for a team of AI agents. A user typed the REQUEST below{files_clause}. Your job is to understand it, not to answer it.

{steps}

RULES FOR THE REWRITTEN REQUEST
- Write it as instructions, in the imperative ("Convert ...", "Write ..."), in one short paragraph.
- Replace "it", "this", "that", "the file", "the code" with exactly what they refer to{file_hint}.
- Keep EVERY requirement the user gave: programming languages, file formats (PDF, Word, Excel ...), length, audience, names, numbers.
- Do NOT add requirements, formats, languages or deliverables the user did not ask for.
- Fix spelling and grammar. Do not answer the request, do not write code, do not explain the topic.
{files_section}
REQUEST: {goal}

Reply with JSON only."""

_STEPS_WITH_FILES = """1. For each uploaded file, summarise in 2-3 sentences what it contains: its subject, and any program in it (the language and the classes or functions it defines), tables or data.
2. Rewrite the REQUEST as one clear, complete instruction that someone who has not seen this conversation could carry out, saying what must be produced and in what order.
3. List the deliverables: each thing the user should receive, in a few words each.
4. Give a short title (at most 10 words) for the main document or program."""

_STEPS_NO_FILES = """1. Rewrite the REQUEST as one clear, complete instruction that someone who has not seen this conversation could carry out, saying what must be produced and in what order. If it is already clear, keep it almost unchanged.
2. List the deliverables: each thing the user should receive, in a few words each.
3. Give a short title (at most 10 words) for the main document or program.
There are no uploaded files: return "files": []."""


def build_prompt(goal: str, files: Sequence[FileDigest],
                 budget_chars: int = 6000) -> str:
    readable = [f for f in files if not f.error]
    if files:
        per_file = max(800, budget_chars // max(1, len(files)))
        sections = []
        for digest in files:
            if digest.error:
                sections.append(f"=== {digest.name} ===\nCould not be read: "
                                f"{digest.error}")
            else:
                sections.append(f"=== {digest.name} ===\n"
                                f"{digest.excerpt(per_file)}")
        files_section = ("\nUPLOADED FILES (already read; their contents are "
                         "shown below)\n" + "\n\n".join(sections) + "\n")
        files_clause = " and uploaded the files shown below"
        names = ", ".join(f.name for f in readable) or "the file"
        file_hint = (f' (for example "the Python program in {readable[0].name}")'
                     if readable and readable[0].code_blocks else
                     f" (for example \"the uploaded file {readable[0].name}\")"
                     if readable else "")
        steps = _STEPS_WITH_FILES
    else:
        files_section, files_clause, file_hint, names = "", "", "", ""
        steps = _STEPS_NO_FILES
    return _PROMPT.format(files_clause=files_clause, steps=steps,
                          file_hint=file_hint, files_section=files_section,
                          goal=(goal or "").strip())


# ---------------------------------------------------------------------------
# the result
# ---------------------------------------------------------------------------


@dataclass
class Brief:
    """The request as the brain understood it."""

    original: str
    request: str
    deliverables: List[str] = field(default_factory=list)
    title: str = ""
    files: List[FileDigest] = field(default_factory=list)
    #: "model" when the rewrite was used, "original" when the person's own
    #: words were kept (no model, a failed call, or a rewrite that failed the
    #: checks).
    source: str = "original"
    notes: List[str] = field(default_factory=list)

    @property
    def rewritten(self) -> bool:
        return self.source == "model" and _norm(self.request) != _norm(self.original)

    def files_for_planner(self) -> str:
        """The files as the planner reads them: one summary each."""
        lines = []
        for digest in self.files:
            if digest.error:
                lines.append(f"- {digest.name}: could not be read ({digest.error})")
                continue
            summary = digest.summary or digest.facts()
            facts = digest.facts()
            lines.append(f"- {digest.name} ({digest.kind_label()}): {summary}")
            if digest.summary and facts not in digest.summary:
                lines.append(f"  Facts: {facts}")
        return "\n".join(lines)

    def as_record(self) -> Dict[str, Any]:
        """What the saved plan keeps."""
        return {"original": self.original, "request": self.request,
                "deliverables": list(self.deliverables), "title": self.title,
                "source": self.source, "notes": list(self.notes),
                "files": [f.as_record() for f in self.files]}

    def as_context(self) -> Dict[str, Any]:
        """What every agent in the run is given about the request."""
        return {"original": self.original, "request": self.request,
                "deliverables": list(self.deliverables), "title": self.title}


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


# ---------------------------------------------------------------------------
# checking the rewrite
# ---------------------------------------------------------------------------


def mask_file_names(text: str, names: Sequence[str]) -> str:
    """The text with each uploaded file's name replaced by a neutral phrase.

    "the program in report.pdf" names a PDF the person *gave*, not one they
    want back. Format detection reads cue words around a format word, and
    "in" is one of them, so a file name left in place reads as a request for
    a PDF. Masking the names before formats are read removes that ambiguity.
    """
    masked = text or ""
    for name in sorted({n for n in names if n}, key=len, reverse=True):
        masked = re.sub(re.escape(name), "the uploaded file", masked,
                        flags=re.IGNORECASE)
    return masked


def _formats(text: str, names: Sequence[str]) -> List[str]:
    from ..agents.deliverables import formats_wanted
    return formats_wanted(mask_file_names(text, names))


def check_rewrite(original: str, rewritten: str,
                  file_names: Sequence[str] = ()) -> Tuple[Optional[str], List[str]]:
    """The rewrite, repaired where that is safe, or None with the reasons.

    A missing format is restored by appending it ("Save it as a PDF."), since
    that is unambiguous. Anything else wrong -- a dropped language, an added
    format, an answer instead of a request -- discards the rewrite.
    """
    problems: List[str] = []
    text = (rewritten or "").strip().strip('"').strip()
    if len(text.split()) < 3:
        return None, ["the rewrite was empty"]
    if "```" in text or text.count("\n") > 12:
        return None, ["the rewrite answered the request instead of restating it"]
    if len(text) > max(900, 6 * len(original or "")):
        return None, ["the rewrite was far longer than the request"]

    # Languages: every one the person named must survive.
    for key in languages.languages_named(original or ""):
        if key not in languages.languages_named(text):
            problems.append(f"the rewrite dropped {languages.get(key).display}")
    if problems:
        return None, problems

    # Formats: none lost (restored), none invented (discarded).
    before = _formats(original, file_names)
    after = _formats(text, file_names)
    added = [f for f in after if f not in before]
    if added:
        return None, [f"the rewrite asked for {', '.join(added).upper()}, which "
                      f"the request did not"]
    missing = [f for f in before if f not in after]
    notes: List[str] = []
    if missing:
        names = {"pdf": "PDF", "docx": "Word (docx) document", "xlsx": "Excel (xlsx) file",
                 "md": "Markdown file", "html": "HTML file", "txt": "text file"}
        text = (text.rstrip(". ") + ". Save it as "
                + " and ".join(names.get(f, f) for f in missing) + ".")
        notes.append(f"restored the requested format(s): {', '.join(missing)}")
    return text, notes


# ---------------------------------------------------------------------------
# the call
# ---------------------------------------------------------------------------


#: Words that point at something the request does not itself contain.
_REFERENCES = re.compile(
    r"\b(?:it|this|these|those|them|the above|above|same|"
    # "that" mostly introduces a clause ("a function that checks ..."); it
    # points at something only at the end of one ("fix that") or before a noun
    # it picks out ("that file").
    r"that(?=\s*(?:[.,;:!?]|$))|that\s+(?:file|document|code|program|script|one|"
    r"image|pdf|report|data)|"
    r"the file|the document|the pdf|the code|the program|the script|the image|"
    r"the data|the attachment|attached|uploaded|mentioned|previous|earlier)\b",
    re.I)


def needs_restating(goal: str, files: Sequence[FileDigest] = ()) -> Tuple[bool, str]:
    """Whether a request is worth a model call to restate, and why.

    A request that names everything it needs is planned as typed: rewriting
    "Write a Python function that checks palindromes" costs twenty seconds and
    can only make it worse. A request with files, or one that leans on words
    like "it" and "this", or that is too short or too long to be a clear
    instruction, is restated.
    """
    text = (goal or "").strip()
    words = text.split()
    if any(not f.error for f in files):
        return True, "files were uploaded"
    if _REFERENCES.search(text):
        return True, "it refers to something it does not name"
    if len(words) < 5:
        return True, "it is very short"
    if len(words) > 45:
        return True, "it is long"
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    if sentences and max(len(s.split()) for s in sentences) > 32:
        return True, "it runs on without punctuation"
    return False, "it is already clear"


class RequestUnderstanding:
    """Summarises the uploads and restates the request, in one model call."""

    def __init__(self, client=None, *, model: Optional[str] = None,
                 mode: Optional[str] = None):
        from ..config import settings
        mode = (mode or settings.BRAIN_UNDERSTAND or "auto").strip().lower()
        if mode in ("true", "1", "yes", "on"):
            mode = "always"
        if mode in ("false", "0", "no"):
            mode = "off"
        self.mode = mode if mode in ("auto", "always", "off") else "auto"
        if client is None and self.mode != "off":
            from ..llm.ollama_client import OllamaClient
            client = OllamaClient(model=model or settings.BRAIN_MODEL,
                                  timeout=settings.BRAIN_LLM_TIMEOUT,
                                  temperature=0.1)
        self.client = client

    @property
    def model(self) -> str:
        return getattr(self.client, "model", "none")

    def will_restate(self, goal: str, files: Sequence[FileDigest] = ()) -> bool:
        if self.mode == "off" or self.client is None:
            return False
        return self.mode == "always" or needs_restating(goal, files)[0]

    async def understand(self, goal: str,
                         files: Sequence[FileDigest] = ()) -> Brief:
        brief = Brief(original=goal, request=goal, files=list(files))
        if self.mode == "off" or self.client is None:
            brief.notes.append("request understanding is off; planning the "
                               "request as typed")
            return brief
        if self.mode == "auto":
            needed, why = needs_restating(goal, files)
            if not needed:
                brief.notes.append(f"planned as typed: {why}")
                return brief

        prompt = build_prompt(goal, files)
        try:
            raw = await self.client.generate(prompt, json_schema=UNDERSTAND_SCHEMA,
                                             max_tokens=700)
        except Exception as exc:  # noqa: BLE001 - the original request still works
            logger.warning("[UNDERSTAND] model call failed: %s: %s",
                           type(exc).__name__, exc)
            brief.notes.append(f"could not restate the request "
                               f"({type(exc).__name__}); planning it as typed")
            return brief

        data = _parse(raw)
        if data is None:
            brief.notes.append("the restatement was unreadable; planning the "
                               "request as typed")
            return brief

        _apply_summaries(brief, data.get("files"))
        names = [f.name for f in files]
        request, notes = check_rewrite(goal, str(data.get("request") or ""), names)
        brief.notes.extend(notes)
        if request is not None:
            brief.request = request
            brief.source = "model"
        else:
            logger.info("[UNDERSTAND] rewrite discarded: %s", "; ".join(notes))

        brief.deliverables = [str(d).strip() for d in (data.get("deliverables") or [])
                              if str(d).strip()][:6] if request is not None else []
        title = str(data.get("title") or "").strip().strip('"#* ')
        if title and len(title.split()) <= 14 and request is not None:
            brief.title = title
        logger.info("[UNDERSTAND] %s -> %s", goal[:120], brief.request[:300])
        return brief


def _parse(raw: str) -> Optional[Dict[str, Any]]:
    import json
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except (ValueError, TypeError):
            return None
    return data if isinstance(data, dict) else None


def _apply_summaries(brief: Brief, items: Any) -> None:
    """Attach each model summary to its file, matched by name."""
    if not isinstance(items, list):
        return
    by_name = {f.name.lower(): f for f in brief.files}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary") or "").strip()
        if not summary or len(summary) < 15:
            continue
        name = str(item.get("name") or "").strip().lower()
        digest = by_name.get(name)
        if digest is None and index < len(brief.files) and len(items) == len(brief.files):
            digest = brief.files[index]
        if digest is not None and not digest.error:
            digest.summary = summary[:700]
