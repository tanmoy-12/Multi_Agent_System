"""Reading a request for a *file* out of the words a task is written in.

This is one question asked in three places, so it is answered once here. The
planner asks it to route a task to an agent that can produce a document; the
scheduler asks it again when it routes the task for real; and the writing agent
asks it to decide which formats to export. When each kept its own answer they
disagreed, and the disagreement was silent: a plan routed "Generate a
professionally formatted PDF report" to the research agent, which answered it as
a research question -- *"No, the evidence does not support generating a
professionally formatted PDF report with citations"* -- and the run finished
"done" with no PDF anywhere.

The module imports nothing from the agents, so both selectors and the writing
agent can use it without a cycle.
"""

from __future__ import annotations

import re
from typing import Dict, List

#: A word naming a file format, and the format ``document_export`` knows it by.
EXPORT_WORDS: Dict[str, str] = {
    "pdf": "pdf", "docx": "docx", "word": "docx", "html": "html",
    "markdown": "md", "txt": "txt", "text": "txt",
    # Excel. "spreadsheet" is here because that is the word people use for the
    # thing; asking for one and being handed a PDF of a table is the failure.
    "xlsx": "xlsx", "excel": "xlsx", "spreadsheet": "xlsx",
}

#: A format word on its own names an input as often as a deliverable: "summarise
#: the PDF I attached" is not a request for a PDF. Something beside it must say
#: the file is being asked for -- a verb or preposition in front of it, or a noun
#: behind it. "read the attached PDF and write a report" asks for neither, which
#: is why "write" is not a trailing cue.
EXPORT_CUES_BEFORE = (
    "save", "saved", "saving", "export", "exported", "write", "written",
    "produce", "produced", "generate", "generated", "prepare", "prepared",
    "deliver", "delivered", "output", "convert", "converted", "send",
    "download", "as", "in", "into", "to", "format", "formatted",
    # Verbs of handing something over. "give me a spreadsheet" and "make me a
    # pdf" are how people actually ask, and without these the request was read
    # as no request at all.
    "give", "gave", "make", "made", "create", "created", "provide", "provided",
    "hand",
    # "attach" and "attached" are deliberately absent: "the attached excel" is
    # the file the person sent, not the file they want back.
)
EXPORT_CUES_AFTER = ("file", "format", "document", "version", "copy", "output")

#: Words that, before a file name, say the file is to be *made*: "save it as
#: report.pdf", "export to notes.docx", "a file named summary.xlsx". Weak cues
#: such as "in" and "to" are left out on purpose -- "the program in guide.pdf"
#: names the input.
_FILENAME_CUES = ("save", "saved", "export", "exported", "named", "called",
                  "as", "output", "download", "produce", "generate", "create")

_EXPORT_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted(EXPORT_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE)

#: Two files is a deliverable; five is a mess.
MAX_EXPORTS = 2

#: What may sit between two formats and still be one request: the noun belonging
#: to the first ("a markdown **file** and an xlsx"), a conjunction, and an
#: article. Any other word in the gap means the second format is being talked
#: about rather than asked for: in "a report about the pdf **standard** and the
#: excel format" the two are not one request.
CONJOINED = re.compile(
    r"^[\s,;/]*(?:" + "|".join(EXPORT_CUES_AFTER) + r")?[\s,;/]*"
    r"(?:and|or|plus|&|as\s+well\s+as)?[\s,]*"
    r"(?:a|an|the)?[\s,]*$",
    re.IGNORECASE)


def formats_in_text(text: str) -> List[str]:
    """File formats the text asks for, in the order they are named.

    A format word counts only when a cue word sits within a short window of it,
    so that "read the attached PDF" does not become a request to write one.

    A format joined to one already accepted is accepted with it: "give me a
    markdown file and an xlsx" asks for two files, and the cue in front of the
    first governs both. Without that rule the second one was dropped, which is
    the worst way to fail -- the person gets a file, just not the one they
    actually wanted.
    """
    found: List[str] = []
    lowered = (text or "").lower()
    previous_end = None
    for match in _EXPORT_WORD_RE.finditer(lowered):
        if match.start() > 0 and lowered[match.start() - 1] == "." and \
                re.search(r"[\w-]$", lowered[:match.start() - 1]):
            # "guide.pdf" is a file's name. Named after "in", "from" or "the
            # program in", it is a file the person gave; only an explicit
            # "save as report.pdf" / "export to notes.docx" asks for one.
            name_start = re.search(r"[\w.-]+$", lowered[:match.start()]).start()
            lead = re.findall(r"[a-z]+", lowered[max(0, name_start - 25):name_start])
            if not any(word in _FILENAME_CUES for word in lead[-3:]):
                continue
        before = re.findall(r"[a-z]+", lowered[max(0, match.start() - 40):match.start()])
        after = re.findall(r"[a-z]+", lowered[match.end():match.end() + 25])
        cued = (any(word in EXPORT_CUES_BEFORE for word in before)
                or any(word in EXPORT_CUES_AFTER for word in after))
        if not cued and found and previous_end is not None:
            cued = bool(CONJOINED.match(lowered[previous_end:match.start()]))
        if not cued:
            continue
        previous_end = match.end()
        fmt = EXPORT_WORDS[match.group(1)]
        if fmt not in found:
            found.append(fmt)
    return found


def formats_wanted(*texts: str) -> List[str]:
    """Every format the given texts ask for, in order, deduplicated.

    Pass the task's own wording first and the overall goal last: a goal that
    mentions a PDF may be describing the file the run was given to read, while
    the task that says "generate a PDF" is asking for one.
    """
    wanted: List[str] = []
    for text in texts:
        for fmt in formats_in_text(text or ""):
            if fmt not in wanted:
                wanted.append(fmt)
    return wanted


def asks_for_a_file(*texts: str) -> bool:
    """Whether these words describe work whose output is a file to hand over.

    Markdown counts here even though the writing agent writes a .md anyway: a
    task that says "produce a markdown file" is still a task whose deliverable
    is a document, and routing it to an agent that cannot write one is the
    failure this answers.
    """
    return bool(formats_wanted(*texts))
