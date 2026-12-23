"""Programming languages: how to name them, recognise them and run them.

Two parts of the system ask about languages, and before this module neither
could answer:

* the **file reader** finds code inside an uploaded PDF or Word document and
  has to say what language it is, so the planner reads "a Python program with
  classes Animal, Dog and Cat" instead of "some text";
* the **coding agent** has to know which language a task wants. It used to
  write Python whatever was asked: "convert this program into Java" produced a
  Python file, because Python was the only language it had ever been told
  about.

The table is deliberately plain data. It imports nothing from the rest of the
project, so the file reader, the planner and the coding agent can all use it
without pulling each other in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Language:
    key: str
    display: str
    extension: str
    #: The tag a markdown fence uses for it.
    fence: str
    #: How it is run here: "python", "java", "node", "c", "cpp", or "" when this
    #: machine has no way to run it and the code is delivered unrun.
    runner: str = ""
    #: Words that name the language in a request.
    names: Tuple[str, ...] = ()
    #: Lines that mark source code as this language, for guessing.
    markers: Tuple[str, ...] = field(default_factory=tuple)
    #: Whether blocks are delimited by braces (used by the static check).
    braces: bool = True


LANGUAGES: Dict[str, Language] = {
    "python": Language(
        "python", "Python", ".py", "python", "python",
        names=("python", "python3", "py"),
        markers=(r"^\s*def \w+\(.*\)\s*(?:->\s*[\w\[\], .]+)?:\s*$",
                 r"^\s*class \w+(?:\(.*\))?:\s*$",
                 r"^\s*(?:from \w[\w.]* )?import \w",
                 r"^\s*if __name__ == ['\"]__main__['\"]:",
                 r"\bself\.\w+", r"^\s*(?:elif|except|finally)\b.*:\s*$",
                 r"\bprint\(", r"^\s*@\w+"),
        braces=False),
    "java": Language(
        "java", "Java", ".java", "java", "java",
        names=("java",),
        markers=(r"\bpublic\s+(?:static\s+)?(?:final\s+)?class\s+\w+",
                 r"\bpublic\s+static\s+void\s+main\s*\(",
                 r"\bSystem\.out\.print", r"^\s*import\s+java\.",
                 r"\b(?:private|protected|public)\s+[\w<>\[\]]+\s+\w+\s*\(",
                 r"@Override\b", r"\bextends\s+\w+\s*\{", r"\bnew\s+\w+\(")),
    "javascript": Language(
        "javascript", "JavaScript", ".js", "javascript", "node",
        names=("javascript", "js", "node.js", "nodejs", "node"),
        markers=(r"\bfunction\s+\w+\s*\(", r"\bconsole\.log\(",
                 r"^\s*(?:const|let|var)\s+\w+\s*=", r"=>\s*[{(]?",
                 r"\bmodule\.exports\b", r"\brequire\(['\"]")),
    "typescript": Language(
        "typescript", "TypeScript", ".ts", "typescript",
        names=("typescript", "ts"),
        markers=(r"^\s*(?:export\s+)?interface\s+\w+",
                 r":\s*(?:string|number|boolean)\b", r"\btype\s+\w+\s*=")),
    "c": Language(
        "c", "C", ".c", "c", "c",
        names=("c", "ansi c", "c language"),
        markers=(r"^\s*#include\s*<(?:stdio|stdlib|string)\.h>",
                 r"\bprintf\s*\(", r"\bint\s+main\s*\(", r"\bmalloc\s*\(")),
    "cpp": Language(
        "cpp", "C++", ".cpp", "cpp", "cpp",
        names=("c++", "cpp", "cplusplus"),
        markers=(r"^\s*#include\s*<(?:iostream|vector|string|map)>",
                 r"\bstd::", r"\bcout\s*<<", r"^\s*using namespace std;",
                 r"\bclass\s+\w+\s*(?::\s*public\s+\w+)?\s*\{")),
    "csharp": Language(
        "csharp", "C#", ".cs", "csharp",
        names=("c#", "csharp", "c sharp", ".net", "dotnet"),
        markers=(r"^\s*using\s+System;", r"\bConsole\.Write",
                 r"\bnamespace\s+\w+", r"\bstatic\s+void\s+Main\s*\(")),
    "go": Language(
        "go", "Go", ".go", "go",
        names=("go", "golang"),
        markers=(r"^\s*package\s+main\b", r"^\s*func\s+\w+\s*\(",
                 r"\bfmt\.Print", r":=")),
    "rust": Language(
        "rust", "Rust", ".rs", "rust",
        names=("rust",),
        markers=(r"^\s*fn\s+\w+\s*\(", r"\blet\s+mut\b", r"\bprintln!\(",
                 r"^\s*impl\b", r"^\s*use\s+std::")),
    "kotlin": Language(
        "kotlin", "Kotlin", ".kt", "kotlin",
        names=("kotlin",),
        markers=(r"^\s*fun\s+\w+\s*\(", r"\bval\s+\w+\s*=", r"\bprintln\(")),
    "ruby": Language(
        "ruby", "Ruby", ".rb", "ruby",
        names=("ruby",),
        markers=(r"^\s*def\s+\w+\s*$", r"^\s*end\s*$", r"\bputs\s"),
        braces=False),
    "php": Language(
        "php", "PHP", ".php", "php",
        names=("php",),
        markers=(r"<\?php", r"\$\w+\s*=", r"\becho\s")),
    "sql": Language(
        "sql", "SQL", ".sql", "sql",
        names=("sql",),
        markers=(r"^\s*SELECT\b.*\bFROM\b", r"^\s*CREATE\s+TABLE\b",
                 r"^\s*INSERT\s+INTO\b"),
        braces=False),
}

DEFAULT_LANGUAGE = "python"

_BY_EXTENSION = {lang.extension: lang for lang in LANGUAGES.values()}
_BY_EXTENSION.update({".pyw": LANGUAGES["python"], ".mjs": LANGUAGES["javascript"],
                      ".cc": LANGUAGES["cpp"], ".cxx": LANGUAGES["cpp"],
                      ".hpp": LANGUAGES["cpp"], ".h": LANGUAGES["c"]})

#: File extensions that are source code.
CODE_EXTENSIONS = frozenset(_BY_EXTENSION)


def get(key: Optional[str]) -> Language:
    return LANGUAGES.get((key or "").lower(), LANGUAGES[DEFAULT_LANGUAGE])


def by_extension(name_or_ext: str) -> Optional[Language]:
    text = (name_or_ext or "").lower()
    ext = text if text.startswith(".") and "/" not in text else (
        "." + text.rsplit(".", 1)[-1] if "." in text else "")
    return _BY_EXTENSION.get(ext)


# ---------------------------------------------------------------------------
# which language a request wants
# ---------------------------------------------------------------------------


def _name_pattern(name: str) -> str:
    # "c++" and "c#" end in symbols, so \b cannot close them.
    escaped = re.escape(name)
    tail = r"(?![\w+#])" if name[-1].isalnum() else ""
    return rf"(?<![\w.+#]){escaped}{tail}"


def _ambiguous(name: str) -> bool:
    """Language names that are also ordinary words or letters."""
    return name in ("c", "go", "py", "js", "ts", "node", "ruby", "rust", "ansi c")


_MODIFIERS = (r"(?:(?:a|an|the|its|idiomatic|equivalent|modern|plain|pure|"
              r"clean|simple|proper|working|complete|full)\s+)*")
_TARGET_LEADS = r"\b(?:in|into|to|using|with|as)\s+" + _MODIFIERS
_CODE_NOUNS = (r"(?:\s+(?:code|program|programme|script|class|classes|version|"
               r"implementation|equivalent|function|functions|source|app|"
               r"application|project|file|example|examples|solution))")


def _mentions(text: str, lang: Language) -> List[Tuple[int, bool]]:
    """Where the text names this language, and whether as a *target*.

    A target is the language something is written in or converted into: "in
    Java", "into Java", "a Java program", "Java code". A bare mention -- "the
    Python program in the PDF" read on its own -- names a *source*.
    """
    hits: List[Tuple[int, bool]] = []
    lowered = (text or "").lower()
    for name in lang.names:
        pattern = _name_pattern(name)
        for match in re.finditer(pattern, lowered):
            start, end = match.span()
            before = lowered[max(0, start - 30):start]
            after = lowered[end:end + 25]
            targeted = bool(re.search(_TARGET_LEADS + r"$", before))
            noun_after = bool(re.match(_CODE_NOUNS, after))
            if _ambiguous(name) and not (targeted or noun_after):
                # "go through the file", "write a c program"? Only accept the
                # short names in a clearly technical position.
                continue
            # "convert the Python program into Java": Python is the source even
            # though a code noun follows it, because something converts it.
            source_side = bool(re.search(
                r"\b(?:convert|translate|port|rewrite|migrate|transform|"
                r"change|turn)\w*\s+(?:the\s+|this\s+|that\s+|my\s+|it\s+|"
                r"existing\s+|given\s+|uploaded\s+|attached\s+)?$", before))
            from_side = bool(re.search(r"\bfrom\s+(?:the\s+|this\s+|my\s+)?$",
                                       before))
            is_target = (targeted or noun_after) and not (source_side or from_side)
            hits.append((start, is_target))
    return hits


def target_language(*texts: str, default: str = DEFAULT_LANGUAGE) -> str:
    """The language a request wants its code written in.

    Read from each text in turn -- the task's own instruction first, then the
    goal -- and the first text that names a language decides. Within one text a
    language named as a target ("into Java", "a Java program") beats one named
    as a source ("the Python program"), and among targets the last one wins:
    "convert the Python code into Java" ends on Java.
    """
    for text in texts:
        if not text:
            continue
        targets: List[Tuple[int, str]] = []
        mentions: List[Tuple[int, str]] = []
        for lang in LANGUAGES.values():
            for position, is_target in _mentions(text, lang):
                (targets if is_target else mentions).append((position, lang.key))
        # A conversion verb with an explicit "into/to X" is the strongest sign.
        convert = re.search(
            r"\b(?:convert|translate|port|rewrite|migrate|transform|re-?implement)\w*\b"
            r".{0,120}?\b(?:in|into|to)\s+" + _MODIFIERS + r"([a-z][a-z+#.]*)",
            text.lower(), re.S)
        if convert:
            word = convert.group(1).rstrip(".,;:")
            for lang in LANGUAGES.values():
                if word in lang.names:
                    return lang.key
        if targets:
            return sorted(targets)[-1][1]
        if mentions:
            return sorted(mentions)[0][1]
    return default


def conversion_target(text: str) -> Optional[str]:
    """The language named after "in"/"into"/"to", if the text names one.

    "Convert it into Java" -> java; "Convert the report into a PDF" -> None.
    The short names that are also English words ("go", "c") only count at the
    end of a clause or before a code noun, so "convert it to go faster" is not
    a request for Go.
    """
    lowered = (text or "").lower()
    pattern = r"\b(?:in|into|to)\s+" + _MODIFIERS + r"([a-z][a-z+#]*(?:\.js)?)"
    for match in re.finditer(pattern, lowered):
        word = match.group(1)
        after = lowered[match.end():match.end() + 25]
        for lang in LANGUAGES.values():
            if word not in lang.names:
                continue
            if _ambiguous(word) and not (re.match(r"\s*(?:[.,;:!?]|$)", after)
                                         or re.match(_CODE_NOUNS, after)):
                continue
            return lang.key
    return None


def languages_named(text: str) -> List[str]:
    """Every language the text names, in order of first mention."""
    found: List[Tuple[int, str]] = []
    for lang in LANGUAGES.values():
        hits = _mentions(text, lang)
        if hits:
            found.append((min(h[0] for h in hits), lang.key))
    return [key for _, key in sorted(found)]


# ---------------------------------------------------------------------------
# what language a piece of source is
# ---------------------------------------------------------------------------


def guess_language(source: str, hint: str = "") -> Optional[str]:
    """The language this source is most likely written in, or None.

    Scored by how many lines carry a language's markers. ``hint`` (a fence tag
    or a file name) wins outright when it names a known language.
    """
    if hint:
        lang = by_extension(hint) or LANGUAGES.get(hint.strip().lower())
        if lang is None:
            for candidate in LANGUAGES.values():
                if hint.strip().lower() in candidate.names:
                    lang = candidate
                    break
        if lang is not None:
            return lang.key
    lines = [line for line in (source or "").splitlines() if line.strip()]
    if not lines:
        return None
    scores: Dict[str, int] = {}
    for lang in LANGUAGES.values():
        compiled = [re.compile(m, re.M) for m in lang.markers]
        score = sum(1 for line in lines if any(p.search(line) for p in compiled))
        if score:
            scores[lang.key] = score
    if not scores:
        return None
    # Java and C# share most of their shape; C and C++ too. The more specific
    # markers are listed first in each, so a tie is broken by table order.
    order = list(LANGUAGES)
    best = max(scores.items(), key=lambda kv: (kv[1], -order.index(kv[0])))
    return best[0] if best[1] >= 1 else None


_CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from \w[\w.]* import |return\b|if .*:$|for .*:$|"
    r"while .*:$|elif |else:|try:|except|with .*:$|print\(|@\w+|"
    r"public |private |protected |static |void |int |String |#include|"
    r"function |const |let |var |fn |package |using |namespace |"
    r"[\w.\[\]]+\s*=\s*.+|[\w.]+\(.*\);?$|[{}];?$|//|/\*|\*/|\*\s)")


def looks_like_code_line(line: str) -> bool:
    """A cheap test for one line of source, used to find code in plain text."""
    stripped = line.rstrip()
    if not stripped.strip():
        return False
    if len(stripped) > 160:
        return False
    if _CODE_LINE.match(stripped):
        # Prose that happens to start "if" or contain "=" is ruled out by its
        # sentence shape: many words, ends in a full stop, no brackets.
        words = stripped.split()
        if (len(words) > 14 and stripped.endswith(".")
                and not re.search(r"[(){}\[\];=]", stripped)):
            return False
        return True
    return False


def defined_names(source: str, language: Optional[str] = None) -> List[str]:
    """Classes and functions the source defines, in order, for a summary."""
    names: List[str] = []
    patterns = [
        r"^\s*class\s+(\w+)",
        r"^\s*def\s+(\w+)",
        r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:final\s+)?"
        r"(?:abstract\s+)?(?:class|interface|enum|record)\s+(\w+)",
        r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)",
        r"^\s*fn\s+(\w+)", r"^\s*func\s+(\w+)", r"^\s*fun\s+(\w+)",
        r"^\s*(?:public|private|protected)\s+(?:static\s+)?[\w<>\[\]]+\s+(\w+)\s*\(",
    ]
    for line in (source or "").splitlines():
        for pattern in patterns:
            match = re.match(pattern, line)
            if match:
                name = match.group(1)
                if name not in names and name not in ("if", "for", "while",
                                                      "switch", "return"):
                    names.append(name)
                break
    return names
