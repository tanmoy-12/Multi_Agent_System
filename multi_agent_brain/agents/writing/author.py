"""Writing the document the person asked for.

The writing agent was built as a reporter. Given a run, it said what was done,
what failed and what is outstanding, and it refused to write anything that did
not come out of an upstream task -- by design, so that a report on a run could
never invent a result. That design is right for a status report and wrong for
almost everything people actually ask a writer for.

"Write documentation explaining each part of this code", "write a blog post
about remote work", "explain OOP and give me a PDF" -- none of these is a
question about the run. They are requests for a document whose subject is the
code, or remote work, or OOP. The reporter answered them with a table of tasks
and a section headed *How this document was produced*, which is how a run
asked for OOP documentation delivered a PDF saying "no code or documentation
was generated".

This module writes the document itself:

* **Material first.** Everything upstream tasks produced -- the program's real
  source and what it printed, a research answer with its numbered sources, an
  analysis with its figures -- is laid out for the model as the thing to write
  *from*. A document about code is written from the code, not from a model's
  idea of what code like that usually looks like.
* **Markdown, not JSON.** A small model asked to put a two-thousand-word
  document with code blocks inside a JSON string escapes it wrong half the
  time. Asked for markdown, it writes markdown.
* **The facts that matter are pasted, not paraphrased.** The full program is
  appended verbatim, its real output beside it, and the reference list is
  built from the sources the research agent actually read. The model writes
  the explanation; it never gets to retype the code or invent a citation.
* **A floor, then a fallback.** A reply that is too short, is a refusal, or
  never mentions the code it was meant to document is retried once with a
  firmer prompt. If that fails too, the agent falls back to the reporter, so
  the person still gets a document rather than nothing.

With no upstream material at all -- "explain how TCP differs from UDP" -- the
document is written from the model's own knowledge, and the contract says so.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...utils import languages
from .findings import Bibliography, Finding

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# when to author, and what kind of document
# ---------------------------------------------------------------------------

#: Only an explicit request for a report *on the run itself* goes to the
#: reporter. Everything else -- including "write a report on batteries" -- is a
#: document about a subject.
_STATUS_REPORT = re.compile(
    r"\b(?:status report|progress report|run report|status update|"
    r"what was (?:done|completed)|report (?:on|of) (?:the )?(?:run|progress|"
    r"status|tasks|execution)|summari[sz]e (?:the )?(?:run|progress|tasks|"
    r"execution))\b", re.I)


def wants_status_report(*texts: str) -> bool:
    return any(_STATUS_REPORT.search(t or "") for t in texts)


@dataclass(frozen=True)
class Kind:
    name: str
    phrase: str
    structure: str
    words: int
    titled: bool = True


KINDS: Dict[str, Kind] = {
    "code_documentation": Kind(
        "code_documentation", "technical documentation for the code below",
        "Start with an Overview of what the program does and how it is "
        "organised. Then give each concept, class or function its own '## ' "
        "section that explains what it does and why, quoting the relevant "
        "lines of the real code in fenced code blocks tagged with the "
        "program's language (the same tag the MATERIAL uses), copied exactly "
        "from the MATERIAL. Finish with a 'How to run it' section and, if the program "
        "printed anything, an 'Example output' section.", 800),
    "tutorial": Kind(
        "tutorial", "a clear, well-structured tutorial",
        "Start with a short introduction. Give each idea its own '## ' "
        "section with a plain explanation and a small, correct example. End "
        "with a short summary.", 1000),
    "report": Kind(
        "report", "a well-structured report",
        "Start with an '## Summary' of the main conclusions. Then use '## ' "
        "sections for the findings, each grounded in the MATERIAL. End with "
        "'## Conclusion'.", 900),
    "article": Kind(
        "article", "an engaging article",
        "Open with a hook, develop the points under '## ' headings, and close "
        "with a short conclusion.", 800),
    "essay": Kind(
        "essay", "a well-argued essay",
        "Introduction with a clear thesis, body sections under '## ' "
        "headings, and a conclusion.", 900),
    "email": Kind(
        "email", "an email",
        "First line: 'Subject: ...'. Then a greeting, a concise body in short "
        "paragraphs, and a sign-off. No markdown headings.", 220,
        titled=False),
    "letter": Kind(
        "letter", "a letter",
        "A greeting, a body in short paragraphs, and a sign-off. No markdown "
        "headings.", 350, titled=False),
    "summary": Kind(
        "summary", "a concise summary",
        "A short overview paragraph, then the key points as a bulleted list.",
        350),
    "readme": Kind(
        "readme", "a README",
        "Sections: what it is, installation or setup, usage with an example, "
        "and notes.", 600),
    "notes": Kind(
        "notes", "study notes",
        "Short sections under '## ' headings with bullet points and small "
        "examples.", 600),
    "document": Kind(
        "document", "a clear, well-structured document",
        "Use a '# ' title and '## ' section headings, with examples where "
        "they help.", 900),
}

_KIND_WORDS: Sequence[Tuple[str, str]] = (
    ("email", r"\b(?:e-?mail|mail to)\b"),
    ("letter", r"\b(?:cover letter|letter)\b"),
    ("readme", r"\breadme\b"),
    ("summary", r"\b(?:summary|summari[sz]e|summarising|summarizing|brief|"
                r"tl;?dr|overview of)\b"),
    ("report", r"\breports?\b"),
    ("article", r"\b(?:article|blog|post)\b"),
    ("essay", r"\bessay\b"),
    ("notes", r"\b(?:notes|cheat ?sheet)\b"),
    ("tutorial", r"\b(?:tutorial|guide|lesson|teach|explain|explanation|"
                 r"how to|introduction to|documentation|document)\b"),
)


#: An explicit request for a summary. It wins over the code-documentation
#: default: "summarise this PDF and give me the key points as a Word document"
#: mentions a *document* only as the file format, and used to come back as a
#: section-by-section walkthrough of the code in it.
_WANTS_SUMMARY = re.compile(r"\b(?:summary|summari[sz]e|summari[sz]ing|key points|"
                            r"main points|key takeaways|takeaways|tl;?dr|gist)\b",
                            re.I)
#: "document" as a file format, not as the verb or the kind of writing.
_FORMAT_DOCUMENT = re.compile(r"\b(?:word|pdf|docx|markdown|text)\s+(?:document|file)\b",
                              re.I)


#: Asking to be taught: a walkthrough beats a summary even when a summary is
#: also wanted ("give me a proper understanding of OOP in Java with a summary").
_TEACH = re.compile(r"\b(?:explain\w*|explanation|understand\w*|guide|tutorial|"
                    r"documentation|docs|walk ?through|teach\w*|learn\w*|"
                    r"how (?:it|they|this|we|you|to|does|do|can)\b)", re.I)
#: A summary as one part of something larger, not the thing itself.
_SUMMARY_AS_PART = re.compile(
    r"\b(?:with|including|plus|and|also|add)\s+(?:a\s+|an\s+|the\s+)?"
    r"(?:short\s+|brief\s+|final\s+|quick\s+)?summary\b", re.I)


#: A file's name: "guide.pdf" says nothing about wanting a guide.
_FILE_NAME = re.compile(r"[\w-]+\.(?:pdf|docx?|pptx?|xlsx?|csv|tsv|txt|md|json|html?|"
                        r"py|java|js|ts|c|cpp|png|jpe?g|gif|webp)\b", re.I)


def _teaching(text: str) -> bool:
    cleaned = _FORMAT_DOCUMENT.sub("file", _FILE_NAME.sub(" ", (text or "").lower()))
    return bool(_TEACH.search(cleaned))


def _summary_is_the_deliverable(text: str) -> bool:
    lowered = _FORMAT_DOCUMENT.sub("file", (text or "").lower())
    return bool(_WANTS_SUMMARY.search(_SUMMARY_AS_PART.sub(" ", lowered)))


def choose_kind(instruction: str, goal: str, has_code: bool,
                original: str = "") -> Kind:
    """The kind of document asked for, read from the task before the goal.

    ``original`` is the person's own wording when ``goal`` is the brain's
    restatement of it: a restatement keeps the requirements but can lose the
    tone -- "a proper understanding" became "provide a summary" -- and the
    tone is what decides between a walkthrough and a summary.
    """
    texts = [t for t in (instruction, goal, original) if t]
    teach = any(_teaching(t) for t in texts)
    if not teach and any(_summary_is_the_deliverable(t) for t in texts):
        return KINDS["summary"]
    if has_code and teach:
        return KINDS["code_documentation"]
    for text in (instruction, goal):
        lowered = _FORMAT_DOCUMENT.sub("file", (text or "").lower())
        if has_code and re.search(r"\b(?:document|documentation|docs|explain|"
                                  r"explanation|describe|walk ?through)\b",
                                  lowered):
            return KINDS["code_documentation"]
        for name, pattern in _KIND_WORDS:
            if re.search(pattern, lowered):
                if name == "tutorial" and has_code:
                    return KINDS["code_documentation"]
                return KINDS[name]
    return KINDS["code_documentation"] if has_code else KINDS["document"]


def target_words(kind: Kind, *texts: str) -> int:
    """How long to make it: what the request says, else the kind's default."""
    blob = " ".join(t for t in texts if t).lower()
    explicit = re.search(r"\b(\d{3,4})\s*(?:-\s*\d{3,4}\s*)?words?\b", blob)
    if explicit:
        return max(80, min(int(explicit.group(1)), 2500))
    if re.search(r"\b(?:detailed|comprehensive|in[- ]depth|thorough|complete|"
                 r"extensive)\b", blob):
        return int(kind.words * 1.5)
    if re.search(r"\b(?:short|brief|concise|quick|one[- ]page)\b", blob):
        return max(120, int(kind.words * 0.5))
    return kind.words


# ---------------------------------------------------------------------------
# the material the document is written from
# ---------------------------------------------------------------------------


@dataclass
class CodeFile:
    name: str
    source: str
    output: str = ""
    ran: bool = True
    note: str = ""
    #: The language it is written in, for the code fences. The coding agent
    #: writes Java, JavaScript and C as well as Python now, and a Java listing
    #: in a ```python fence is highlighted as Python in every renderer.
    language: str = "python"
    #: Where it came from: "task" (a program an upstream task wrote and ran)
    #: or "upload" (the person's own file, which nobody here ran).
    origin: str = "task"

    @property
    def fence(self) -> str:
        return languages.get(self.language).fence if self.language else ""


@dataclass
class Material:
    code: List[CodeFile] = field(default_factory=list)
    #: (heading, text, agent) for every prose result upstream.
    texts: List[Tuple[str, str, str]] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    figures: List[Tuple[str, str]] = field(default_factory=list)
    #: Things that went wrong upstream that the reader should know about.
    caveats: List[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.code or self.texts)


def gather(findings: Sequence[Finding], bibliography: Bibliography,
           gaps: Sequence[Dict[str, Any]] = ()) -> Material:
    material = Material()
    for finding in findings:
        contract = finding.contract or {}
        if not finding.succeeded:
            reason = (finding.error or "it did not complete").strip()
            material.caveats.append(
                f"The {finding.label.lower()} step ({finding.task_id}) did not "
                f"complete: {reason[:200]}")
            continue

        if finding.kind == "python_program":
            source = str(contract.get("source_code") or "")
            if source.strip():
                verification = contract.get("verification") or {}
                # ``ran_clean`` is the coding agent's own verdict. The kind is
                # only a fallback for older contracts, and it has four failure
                # values -- code, environment, timeout and policy -- not three.
                if "ran_clean" in verification:
                    ran = bool(verification.get("ran_clean"))
                else:
                    ran = str(verification.get("kind") or "") not in (
                        "environment", "code", "timeout", "policy")
                name = str(contract.get("program_file") or "program.py")
                material.code.append(CodeFile(
                    name=name,
                    source=source,
                    output=str(contract.get("stdout") or "").strip(),
                    ran=ran,
                    note=("" if ran else
                          str(verification.get("summary") or "")),
                    language=str(contract.get("language")
                                 or languages.guess_language(source, name)
                                 or "python")))
                continue

        text = finding.answer or ""
        if finding.citations_index_sources:
            text = bibliography.renumber(text, finding.task_id)
        if text.strip():
            material.texts.append((finding.heading or finding.label,
                                   text.strip(), finding.agent_id))
        for figure in (contract.get("figures") or []):
            if isinstance(figure, dict) and figure.get("path"):
                material.figures.append((str(figure["path"]),
                                         str(figure.get("caption")
                                             or figure.get("title") or "")))

    material.references = list(bibliography.reference_lines())
    for gap in gaps or ():
        material.caveats.append(
            f"Not done: {gap.get('description') or gap.get('task_id')} -- "
            f"{gap.get('reason') or 'outside what this system can do'}")
    return material


def add_uploaded_files(material: Material, files: Sequence[Dict[str, Any]],
                       programs: Sequence[Dict[str, Any]] = (),
                       budget_chars: int = 9000) -> None:
    """Add what the person uploaded to the material the document is written from.

    The file reader read every upload before planning. Its text goes in as
    material in its own right -- "summarise this report as a Word document"
    has no upstream task at all, and used to be written from nothing.

    The program in an upload is added as code only when no upstream task wrote
    one: documenting the person's own script needs its source, but beside a
    Java program converted from it the original reads better as reference
    text (which already contains it) than as a second appendix.
    """
    readable = [f for f in files if f.get("readable")]
    if not readable:
        return
    if programs and not material.code:
        for program in programs[:2]:
            material.code.append(CodeFile(
                name=str(program.get("file") or "uploaded program"),
                source=str(program.get("source") or ""),
                language=str(program.get("language") or "python"),
                origin="upload"))
    share = max(1500, budget_chars // len(readable))
    task_languages = {c.language for c in material.code if c.origin == "task"}
    for entry in readable:
        name = str(entry.get("name") or "file")
        text = str(entry.get("text") or entry.get("description") or "").strip()
        summary = str(entry.get("summary") or "").strip()
        if not text and not summary:
            continue
        body = text if len(text) <= share else text[:share] + " ..."
        if summary:
            body = f"(Summary: {summary})\n{body}"
        heading = f"Uploaded file: {name}"
        upload_languages = {str(b.get("language")) for b in entry.get("code_blocks") or []
                            if isinstance(b, dict) and b.get("language")}
        if task_languages and upload_languages and not (upload_languages & task_languages):
            # A program converted from this file: the document is about the
            # new version. Said outright, because a small model otherwise
            # carries the original's vocabulary ("__init__") into a document
            # about Java.
            original = ", ".join(sorted(languages.get(l).display
                                        for l in upload_languages))
            heading += (f" -- the ORIGINAL {original} version, for comparison "
                        f"only; the document is about the program above")
        material.texts.append((heading, body, "uploaded_file"))


def _material_block(material: Material, budget_chars: int) -> str:
    """The material as the model reads it, cut to fit the context window."""
    parts: List[str] = []
    remaining = budget_chars

    for code in material.code:
        source = code.source
        if len(source) > remaining * 0.7:
            source = source[:int(remaining * 0.7)] + "\n# ... (truncated)"
        origin = (" (from the user's uploaded file)"
                  if code.origin == "upload" else "")
        block = f"### Program: {code.name}{origin}\n```{code.fence}\n{source}\n```"
        if code.output:
            label = ("When run, it printed this before it failed"
                     if not code.ran else "When run, it printed")
            block += f"\n{label}:\n```\n{code.output[:1500]}\n```"
        if not code.ran and code.note:
            # Said to the model in so many words, so the document cannot
            # present output from a crashed run as a working demo.
            block += (f"\nIMPORTANT: this program does NOT run cleanly: "
                      f"{code.note}. Say so in the document; do not present "
                      f"it as working.")
        parts.append(block)
        remaining -= len(block)

    for heading, text, agent in material.texts:
        if remaining <= 400:
            break
        body = text if len(text) <= remaining else text[:remaining] + " ..."
        parts.append(f"### {heading} (from the {agent.replace('_', ' ')})\n"
                     f"{body}")
        remaining -= len(body) + len(heading) + 40

    if material.references:
        refs = "\n".join(f"[{i}] {line}" for i, line in
                         enumerate(material.references, start=1))
        parts.append(f"### SOURCES (cite as [1], [2], ...)\n{refs[:3000]}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# the prompt
# ---------------------------------------------------------------------------

AUTHOR_SYSTEM = ("You are an expert writer and teacher. You write clear, "
                 "accurate, well-organised documents in Markdown. You never "
                 "talk about yourself, the request, or how the document was "
                 "made -- you just write the document.")

AUTHOR_PROMPT = """Write {phrase}.

THE REQUEST: {goal}
YOUR PART OF IT: {instruction}

{material_section}
HOW TO WRITE IT
- {title_rule}
- {structure}
- {grounding}
- Write about {words} words. Be concrete and correct; use examples.
- Do NOT add a preamble ("Sure, here is...") or a closing remark. Do NOT mention tasks, agents, tools, or this request.

Write the complete document now."""

_TITLE_RULE = "Begin with one '# ' title line that names the subject."
_NO_TITLE_RULE = "Do not use markdown headings."

_WITH_SOURCES = ("Support factual claims with the numbered SOURCES, citing "
                 "them inline as [1], [2]. Only cite numbers listed under "
                 "SOURCES. Do not write a reference list; it is added for you.")
_WITH_CODE = ("Explain the real program in the MATERIAL. Quote it exactly; do "
              "not invent functions, classes or output that are not there. "
              "The full listing is appended for you, so quote only the parts "
              "you are explaining.")
_WITH_MATERIAL = ("Base the document on the MATERIAL. Do not add figures or "
                  "claims that it does not support.")
_FROM_KNOWLEDGE = ("There is no material for this one: write it from your own "
                   "knowledge, accurately, with correct examples.")


def build_prompt(goal: str, instruction: str, kind: Kind, words: int,
                 material: Material, material_chars: int = 12000) -> str:
    if material.empty:
        material_section = ""
        grounding = _FROM_KNOWLEDGE
    else:
        material_section = ("MATERIAL (the results you must write from)\n"
                            + _material_block(material, material_chars) + "\n")
        rules = []
        if material.code:
            rules.append(_WITH_CODE)
        if material.references:
            rules.append(_WITH_SOURCES)
        if not rules:
            rules.append(_WITH_MATERIAL)
        grounding = " ".join(rules)
    return AUTHOR_PROMPT.format(
        phrase=kind.phrase, goal=goal.strip() or instruction.strip(),
        instruction=instruction.strip() or goal.strip(),
        material_section=material_section,
        title_rule=_TITLE_RULE if kind.titled else _NO_TITLE_RULE,
        structure=kind.structure, grounding=grounding, words=words)


# ---------------------------------------------------------------------------
# cleaning what comes back
# ---------------------------------------------------------------------------

_PREAMBLE = re.compile(
    r"^(?:sure|certainly|of course|absolutely|okay|ok|great|here(?:'s| is| are)|"
    r"below is|i(?:'ve| have) (?:written|prepared|created)|this document)\b",
    re.I)
_SIGNOFF = re.compile(
    r"^(?:i hope|hope this|let me know|feel free|if you have any|please let "
    r"me know|this (?:document|tutorial|guide|report) (?:provides|covers|has)|"
    r"note: this|happy coding)\b", re.I)
_REFUSAL = re.compile(
    r"^\s*(?:i(?:'m| am) sorry|i cannot|i can't|i am unable|as an ai|"
    r"unfortunately,? i)\b", re.I)


def clean(text: str, kind: Kind, title: str) -> str:
    """The model's markdown, without the chatter around it."""
    text = (text or "").replace("\r\n", "\n").strip()
    # A whole reply wrapped in a ```markdown fence.
    fenced = re.match(r"^```(?:markdown|md)?\s*\n(.*)\n```\s*$", text, re.S)
    if fenced:
        text = fenced.group(1).strip()

    lines = text.split("\n")
    # Chatter before the document starts.
    while lines and (not lines[0].strip() or (
            _PREAMBLE.match(lines[0].strip())
            and not lines[0].lstrip().startswith("#"))):
        if kind.titled or not lines[0].strip().lower().startswith("subject"):
            lines.pop(0)
        else:
            break
    # Chatter after it ends.
    while lines and (not lines[-1].strip() or _SIGNOFF.match(lines[-1].strip())):
        lines.pop()
    text = "\n".join(lines).strip()

    # "Setext" underlines: some models put a row of === or --- under every
    # heading that already has its '#'. The renderer reads a --- line as a
    # horizontal rule and a === line as a paragraph of equals signs, so a
    # document comes out striped with junk.
    text = re.sub(r"(?m)^(#{1,6}\s+[^\n]+)\n[ \t]*(?:={3,}|-{3,})[ \t]*$",
                  r"\1", text)

    if text.count("```") % 2:
        text += "\n```"

    if kind.titled and not re.match(r"^#\s+\S", text):
        # A '## ' first heading is promoted rather than a second title added.
        if re.match(r"^##\s+\S", text):
            text = text[1:]
        else:
            text = f"# {title}\n\n{text}"
    return text


def strip_bad_citations(text: str, references: int) -> str:
    """Remove [n] markers that point at no source.

    A citation that resolves to nothing is worse than none, because the
    brackets claim a check that never happened.
    """
    def keep(match: "re.Match") -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(0))]
        if numbers and all(1 <= n <= references for n in numbers):
            return match.group(0)
        return ""
    cleaned = re.sub(r"\s?\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]", keep, text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)


def problems_with(text: str, kind: Kind, words: int,
                  material: Material) -> List[str]:
    """Why a draft is not good enough to hand over, or nothing."""
    found: List[str] = []
    count = len(re.findall(r"\b\w+\b", text))
    floor = 40 if kind.name in ("email", "letter") else min(150, words // 3)
    if count < floor:
        found.append(f"it is only {count} words long")
    if _REFUSAL.match(text):
        found.append("it is a refusal")
    if material.code:
        names = set()
        for code in material.code:
            names |= set(languages.defined_names(code.source, code.language))
        names = {n for n in names if not n.startswith("_") and n != "main"}
        if names and not any(re.search(rf"\b{re.escape(n)}\b", text)
                             for n in names):
            found.append("it never mentions anything defined in the code it "
                         "documents")
    return found


# ---------------------------------------------------------------------------
# the parts that are pasted, not written
# ---------------------------------------------------------------------------


def appendices(material: Material, kind: Kind) -> str:
    """The full code, its output, the references and the caveats, verbatim."""
    parts: List[str] = []
    if kind.titled and material.code:
        for code in material.code:
            parts.append(f"## Appendix: full source of `{code.name}`\n\n"
                         f"```{code.fence}\n{code.source.rstrip()}\n```")
            if code.output:
                label = ("Output when run, before it failed" if not code.ran
                         else "Output when run")
                parts.append(f"**{label}:**\n\n```\n"
                             f"{code.output.rstrip()[:4000]}\n```")
            if not code.ran and code.note:
                # Stated whether or not it printed anything first. A crash
                # after some output is still a crash, and output shown
                # without this line reads as a working demo.
                parts.append(f"> **Note:** this program does not run cleanly "
                             f"yet: {code.note}")
    if material.figures and kind.titled:
        lines = [f"- {caption or 'Figure'}: `{path}`"
                 for path, caption in material.figures]
        parts.append("## Figures\n\n" + "\n".join(lines))
    if material.references:
        lines = [f"{i}. {line}" for i, line in
                 enumerate(material.references, start=1)]
        parts.append("## References\n\n" + "\n".join(lines))
    if material.caveats:
        parts.append("## Notes\n\n" + "\n".join(f"- {c}"
                                                 for c in material.caveats))
    return "\n\n".join(parts)


_LEAD_IN = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|i want you to\s+|i need\s+)*"
    r"(?:write|create|generate|make|produce|prepare|draft|give me|build|"
    r"implement|research|find|explain|describe|summari[sz]e|document|"
    r"compose|put together)\b"
    r"(?:\s+(?:me|us)\b)?(?:\s+(?:an|a|the|some)\b)?"
    r"(?:\s+(?:detailed|short|brief|complete|comprehensive|simple)\b)?"
    r"(?:\s+(?:python\s+)?(?:code|program|script|documentation|document|"
    r"report|article|blog post|post|essay|guide|tutorial|summary|pdf|"
    r"explanation|overview|notes)\b)?"
    r"(?:\s+(?:to\s+(?:explain|describe|show|demonstrate|cover|teach)|on|"
    r"about|of|for|explaining|describing|covering|that explains))?\s*",
    re.I)
_SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of",
          "on", "or", "the", "to", "vs", "with"}


def subject_title(goal: str) -> str:
    """A title naming what the document is about, read from the request.

    "Write a code to explain object oriented principles in python & also ..."
    becomes "Object Oriented Principles in Python". Used only when the model
    did not give the document a title of its own.
    """
    from ...planning.deliverable import clauses
    first = (clauses(goal) or [goal or ""])[0]
    subject = _LEAD_IN.sub("", first.strip()).strip(" .,:;")
    subject = re.sub(r"\s+(?:and|&)\s+(?:save|export|generate|give)\b.*$",
                     "", subject, flags=re.I)
    if len(subject.split()) < 2:
        subject = first.strip()
    words = subject.split()[:12]
    titled = []
    for index, word in enumerate(words):
        lower = word.lower()
        if index and lower in _SMALL:
            titled.append(lower)
        elif word.isupper() and len(word) > 1:
            titled.append(word)          # keep acronyms: API, OOP, TCP
        elif lower in ("python", "javascript", "java", "sql", "rust", "go"):
            titled.append(lower.capitalize())
        else:
            titled.append(word[:1].upper() + word[1:])
    return " ".join(titled) or "Document"


def first_title(text: str, fallback: str) -> str:
    match = re.search(r"^#\s+(.+)$", text, re.M)
    if match:
        return match.group(1).strip().strip("#").strip()
    subject = re.search(r"^subject:\s*(.+)$", text, re.M | re.I)
    if subject:
        return subject.group(1).strip()
    return fallback


# ---------------------------------------------------------------------------
# writing it
# ---------------------------------------------------------------------------


@dataclass
class Authored:
    markdown: str
    title: str
    kind: str
    model_calls: int
    from_knowledge: bool
    problems: List[str] = field(default_factory=list)


async def author(client, *, goal: str, instruction: str, title: str,
                 material: Material, num_ctx: int,
                 attempts: int = 2, original: str = "") -> Optional[Authored]:
    """Write the document. ``None`` if no acceptable draft came back.

    ``original`` is the person's own words when ``goal`` is the brain's
    restatement; it helps decide what kind of document they meant.
    """
    kind = choose_kind(instruction, goal, bool(material.code), original=original)
    words = target_words(kind, instruction, goal, original)
    # Tokens are about 1.4 per English word, and code blocks run higher.
    max_tokens = int(min(3500, words * 1.8 + 400))
    prompt = build_prompt(goal, instruction, kind, words, material)
    calls = 0
    problems: List[str] = []

    for attempt in range(1, attempts + 1):
        try:
            raw = await client.generate(
                prompt, system=AUTHOR_SYSTEM, num_ctx=num_ctx,
                max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001 - the reporter is the fallback
            logger.warning("[AUTHOR] model call failed: %s: %s",
                           type(exc).__name__, exc)
            return None
        calls += 1
        draft = clean(raw, kind, title)
        draft = strip_bad_citations(draft, len(material.references))
        problems = problems_with(draft, kind, words, material)
        if not problems:
            body = draft
            extra = appendices(material, kind)
            if extra:
                body = f"{draft.rstrip()}\n\n{extra}\n"
            return Authored(markdown=body.strip() + "\n",
                            title=first_title(draft, title), kind=kind.name,
                            model_calls=calls, from_knowledge=material.empty)
        logger.info("[AUTHOR] draft %d rejected: %s", attempt,
                    "; ".join(problems))
        prompt = (prompt + "\n\nYour previous attempt was rejected because "
                  + "; ".join(problems) + ". Write the full document this "
                  "time, following every rule above.")
    logger.warning("[AUTHOR] no acceptable draft after %d attempt(s): %s",
                   attempts, "; ".join(problems))
    return None
