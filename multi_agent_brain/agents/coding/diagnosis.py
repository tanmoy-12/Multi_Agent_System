"""Telling a bug apart from a missing library, before spending a repair on it.

The agent used to treat every non-zero exit as a defect in the code it had just
written, and send it back to the model to be fixed. Twice. A live run:

    import markdown
    ModuleNotFoundError: No module named 'markdown'

    -> repair 1 (87s): still imports markdown
    -> repair 2 (85s): switches to pdfkit, which is also not installed
    -> FAILED, and the source code is thrown away

No edit to that file could have worked. ``markdown`` is not installed, the
sandbox cannot install it, and the model has no way to know what is. Four
minutes bought nothing, and the user got neither the code nor an explanation --
only a traceback about a module they had never heard of.

So a failure is classified before anything is done about it:

``CLEAN``
    It ran and exited zero.

``CODE``
    A defect in the program: a syntax error, a name that does not exist, an
    assertion that does not hold. **Worth one repair**, because editing the file
    is exactly what fixes it.

``ENVIRONMENT``
    Something missing outside the program: a library that is not installed, a
    binary that is not on PATH, an input file that does not exist, no network.
    **Never repaired.** It is reported to the user as what it is, in a sentence
    naming what to install, and the code is delivered anyway -- it may well be
    correct, and the user is the one who can install things.

``NO_OUTPUT``
    It ran clean and printed nothing. Not a failure at all: a module defining a
    function for something else to import has no ``__main__`` and should not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

CLEAN = "clean"
CODE = "code"
ENVIRONMENT = "environment"
TIMEOUT = "timeout"
#: The program is fine; this sandbox will not execute it. A script that was
#: asked to use `requests`, or to read from `input()`, is not defective for
#: doing so -- it simply cannot be smoke-tested here.
POLICY = "policy"

#: ``No module named 'x'`` -- the single most common wasted repair.
_MISSING_MODULE = re.compile(
    r"(?:ModuleNotFoundError|ImportError):.*?No module named ['\"]([\w.]+)['\"]",
    re.IGNORECASE | re.DOTALL)

#: ``cannot import name 'x' from 'y'`` -- the library is installed but is the
#: wrong version. Still not something editing this file reliably fixes.
_BAD_IMPORT = re.compile(
    r"ImportError: cannot import name ['\"]([\w.]+)['\"] from ['\"]([\w.]+)['\"]")

#: An external binary the program shells out to.
_MISSING_BINARY = re.compile(
    r"(?:FileNotFoundError.*?(?:No such file or directory|cannot find the file).*?"
    r"['\"]([^'\"]+\.exe|[^'\"/\\]+)['\"]"
    r"|No wkhtmltopdf executable found"
    r"|is not recognized as an internal or external command)",
    re.IGNORECASE | re.DOTALL)

#: A file the program expected to be given.
_MISSING_FILE = re.compile(
    r"FileNotFoundError:.*?No such file or directory: ['\"]([^'\"]+)['\"]",
    re.IGNORECASE | re.DOTALL)

#: The sandbox has no network, by design.
_NETWORK = re.compile(
    r"(?:URLError|ConnectionError|ConnectionRefusedError|NewConnectionError|"
    r"gaierror|Temporary failure in name resolution|"
    r"Failed to establish a new connection|getaddrinfo failed)",
    re.IGNORECASE)

#: A defect in the program, and the kind of thing a repair genuinely fixes.
_CODE_FAULTS = (
    "SyntaxError", "IndentationError", "TabError", "NameError",
    "AttributeError", "TypeError", "ValueError", "KeyError", "IndexError",
    "AssertionError", "ZeroDivisionError", "UnboundLocalError",
    "RecursionError", "StopIteration", "UnicodeDecodeError",
)

#: Modules that ship with Python. A missing one of these is not an environment
#: problem -- it is almost always the program misspelling a name.
_STDLIB_HINT = {
    "os", "sys", "re", "json", "math", "time", "random", "pathlib", "typing",
    "collections", "itertools", "functools", "datetime", "sqlite3", "csv",
    "subprocess", "threading", "asyncio", "dataclasses", "enum", "io",
    "unittest", "argparse", "logging", "hashlib", "textwrap", "statistics",
}


@dataclass
class Diagnosis:
    """What went wrong, and whether editing the code could fix it."""
    kind: str
    #: One sentence for the user. Never a raw traceback.
    summary: str
    #: What they would need to do, when it is not the code's fault.
    remedy: str = ""
    #: The package, binary or file that is missing, if one is.
    missing: Optional[str] = None

    @property
    def repairable(self) -> bool:
        """Is this worth sending back to the model?"""
        return self.kind == CODE

    @property
    def ok(self) -> bool:
        return self.kind == CLEAN

    def as_dict(self) -> Dict[str, object]:
        return {"kind": self.kind, "summary": self.summary,
                "remedy": self.remedy, "missing": self.missing}


def _tail(text: str, limit: int = 400) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def diagnose(run: Optional[dict]) -> Diagnosis:
    """Classify the result of running the generated program."""
    if not run:
        return Diagnosis(CODE, "the program was never run")

    if run.get("timed_out"):
        return Diagnosis(
            TIMEOUT,
            "the program was still running when the sandbox timed it out",
            remedy="It may be waiting for input, or looping. Run it yourself "
                   "to see where it stops.")

    if run.get("exit_code") == 0:
        return Diagnosis(CLEAN, "the program ran and exited cleanly")

    output = f"{run.get('stderr') or ''}\n{run.get('stdout') or ''}"

    match = _MISSING_MODULE.search(output)
    if match:
        module = match.group(1).split(".")[0]
        if module not in _STDLIB_HINT:
            return Diagnosis(
                ENVIRONMENT,
                f"the program needs the '{module}' package, which is not "
                f"installed here",
                remedy=f"Install it with: pip install {module}",
                missing=module)
        # A standard-library module reported missing means the name is wrong.
        return Diagnosis(
            CODE, f"the program imports '{module}', which does not resolve")

    match = _BAD_IMPORT.search(output)
    if match:
        name, module = match.group(1), match.group(2)
        return Diagnosis(
            ENVIRONMENT,
            f"'{module}' is installed but has no '{name}'; it is probably a "
            f"different version than the code expects",
            remedy=f"Check the installed version of {module}.",
            missing=module)

    match = _MISSING_FILE.search(output)
    if match:
        path = match.group(1)
        return Diagnosis(
            ENVIRONMENT,
            f"the program expected a file that is not there: {path}",
            remedy="Put the file in the workspace, or pass its path in.",
            missing=path)

    if _MISSING_BINARY.search(output):
        return Diagnosis(
            ENVIRONMENT,
            "the program calls an external program that is not installed here",
            remedy="Install the tool it shells out to, or run it on a machine "
                   "that has it.")

    if _NETWORK.search(output):
        return Diagnosis(
            ENVIRONMENT,
            "the program tried to reach the network, which the sandbox blocks",
            remedy="Run it outside the sandbox if it genuinely needs network "
                   "access.")

    for fault in _CODE_FAULTS:
        if fault in output:
            first = ""
            for line in reversed(output.splitlines()):
                if fault in line:
                    first = line.strip()
                    break
            return Diagnosis(CODE, first or f"{fault} while running the program")

    return Diagnosis(CODE, _tail(output, 200) or "the program exited non-zero")


def verification_note(diagnosis: Diagnosis, repairs: int, delivered: bool = True
                      ) -> str:
    """A line for the user, in the voice of someone handing over work."""
    if diagnosis.ok:
        checked = (f" after {repairs} fix" + ("es" if repairs != 1 else "")
                   if repairs else "")
        return f"Ran it{checked}: clean exit."
    if diagnosis.kind == ENVIRONMENT:
        tail = f" {diagnosis.remedy}" if diagnosis.remedy else ""
        return (f"Could not run it here: {diagnosis.summary}.{tail} "
                f"The code is below either way.")
    if diagnosis.kind == TIMEOUT:
        return f"Did not finish: {diagnosis.summary}. The code is below."
    if diagnosis.kind == POLICY:
        tail = f" {diagnosis.remedy}" if diagnosis.remedy else ""
        return (f"Not run here: {diagnosis.summary}.{tail} The code is below "
                f"and is saved alongside this task; run it where that is "
                f"allowed.")
    attempted = (f" I tried {repairs} fix" + ("es" if repairs != 1 else "")
                 + " and it still fails" if repairs else "")
    return (f"It does not run yet: {diagnosis.summary}.{attempted}. "
            f"The code is below; tell me what it should do differently and "
            f"I will fix it.")


# ---------------------------------------------------------------------------
# languages other than Python
# ---------------------------------------------------------------------------

#: The first line of a compiler's complaint: "Main.java:5: error: ...",
#: "hello.cpp:3:5: error: ...".
_COMPILE_ERROR = re.compile(r"^[^\n]*?:\d+(?::\d+)?:\s*(?:fatal\s+)?error:\s*(.+)$",
                            re.M | re.I)
#: The line naming a runtime failure: "Exception in thread "main" java...",
#: "TypeError: x is not a function".
_RUNTIME_ERROR = re.compile(
    r"^(?:Exception in thread \"\w+\" )?((?:[\w.]+\.)?\w*(?:Exception|Error)\b.*)$",
    re.M)
_JAVA_NETWORK = re.compile(r"java\.net\.\w+Exception|ENOTFOUND|ECONNREFUSED", re.I)


def diagnose_other(run: Optional[dict], language_display: str) -> Diagnosis:
    """``diagnose`` for a compiled or Node program run by ``code_runner``."""
    if not run:
        return Diagnosis(CODE, "the program was never run")
    if run.get("unsupported") or run.get("error_type") == "ENVIRONMENT":
        return Diagnosis(
            ENVIRONMENT,
            str(run.get("error") or f"there is no {language_display} toolchain here"),
            remedy=f"Install a {language_display} toolchain to run it; the code is "
                   f"complete either way.",
            missing=run.get("missing"))
    if run.get("timed_out"):
        return Diagnosis(
            TIMEOUT,
            "the program was still running when the sandbox timed it out",
            remedy="It may be waiting for input, or looping. Run it yourself to see "
                   "where it stops.")
    if run.get("exit_code") == 0:
        return Diagnosis(CLEAN, "the program compiled, ran and exited cleanly")

    output = f"{run.get('stderr') or ''}\n{run.get('stdout') or ''}"
    if run.get("phase") == "compile":
        match = _COMPILE_ERROR.search(output)
        detail = match.group(1).strip() if match else _tail(output, 200)
        return Diagnosis(CODE, f"it does not compile: {detail}")
    if _JAVA_NETWORK.search(output):
        return Diagnosis(
            ENVIRONMENT,
            "the program tried to reach the network, which the sandbox blocks",
            remedy="Run it outside the sandbox if it genuinely needs network access.")
    match = _RUNTIME_ERROR.search(output)
    if match:
        return Diagnosis(CODE, match.group(1).strip()[:200])
    return Diagnosis(CODE, _tail(output, 200)
                     or f"the program exited with status {run.get('exit_code')}")
