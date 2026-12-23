import ast
import re
import sys
from typing import List, Optional

from pydantic import BaseModel, Field

# Modules this sandbox will not execute. Note what this list is and is not: it
# decides whether the generated program may be *run here*, not whether the
# program is any good. "Write a script that downloads a page with requests" is
# a perfectly ordinary request, and the right answer is the script plus an
# honest note that it was not executed -- not a refusal, and not two wasted
# repair attempts asking a model to stop using the library it was asked to use.
BLOCKED_MODULES = {"subprocess", "socket", "ctypes", "multiprocessing",
                   "shutil", "urllib", "requests", "httpx"}
BLOCKED_FUNCS = {"eval", "exec", "input", "breakpoint"}

#: Attribute calls refused wherever they appear. Deleting a tree is the one
#: thing worth stopping whatever its receiver is called.
BLOCKED_ATTRS = {"rmtree", "unlink"}

#: Attribute calls refused only on these receivers. ``system`` and ``popen``
#: used to be matched on the attribute name alone, so ``platform.system()`` --
#: which just names the operating system -- was reported as a blocked call and
#: the program was never written to disk.
BLOCKED_QUALIFIED_ATTRS = {
    ("os", "system"), ("os", "popen"), ("os", "unlink"), ("os", "remove"),
    ("subprocess", "run"), ("subprocess", "call"), ("subprocess", "Popen"),
    ("shutil", "rmtree"),
}


class ValidationResult(BaseModel):
    #: Safe to execute in this sandbox. False does not mean the code is wrong.
    ok: bool
    issues: List[str] = Field(default_factory=list)
    # Advisory only: recorded in metadata, never fails the task on their own.
    warnings: List[str] = Field(default_factory=list)
    #: Why the sandbox will not run it, when that is the only objection. The
    #: code itself parses and may be exactly what was asked for.
    unsafe: List[str] = Field(default_factory=list)

    @property
    def is_broken(self) -> bool:
        """Whether the code is defective, as opposed to merely unrunnable here.

        Only this is worth sending back to the model. Asking it to repair a
        blocked import produces the same import again, because the import is
        what the task called for.
        """
        return bool(self.issues)

    @property
    def can_write(self) -> bool:
        """Whether there is something worth handing over.

        Code the sandbox will not run is still the deliverable. Withholding it
        leaves the person with nothing to download.
        """
        return not self.issues


class TestFailureKind:
    """Why a generated test script failed.

    HARNESS  - the test script itself is broken (bad import, syntax, undefined name).
               Says nothing about the correctness of the program under test.
    ASSERTION- the test ran and an assertion about the program's behaviour failed.
               This is the only kind that is real evidence the program is wrong.
    PROGRAM  - importing the module raised, i.e. the program is broken at import time.
    UNKNOWN  - could not classify.
    """
    HARNESS = "HARNESS"
    ASSERTION = "ASSERTION"
    PROGRAM = "PROGRAM"
    UNKNOWN = "UNKNOWN"


def classify_test_failure(stderr: str, module_stem: str) -> str:
    """Classify a failing test run from its traceback.

    The distinction matters: a program that runs correctly should not be reported as a
    task failure merely because the LLM wrote an unusable test for it.
    """
    text = stderr or ""
    if not text.strip():
        return TestFailureKind.UNKNOWN

    last_line = ""
    for line in reversed(text.strip().splitlines()):
        if line.strip():
            last_line = line.strip()
            break

    if last_line.startswith("AssertionError") or last_line == "AssertionError":
        return TestFailureKind.ASSERTION

    # A failure raised while importing the module under test points at the program.
    if f"import {module_stem}" in text and "ModuleNotFoundError" not in text:
        return TestFailureKind.PROGRAM

    harness_markers = (
        "ModuleNotFoundError", "ImportError", "SyntaxError", "IndentationError",
        "NameError", "AttributeError: module", "TypeError: ", "TabError",
    )
    if any(marker in last_line or marker in text for marker in harness_markers):
        return TestFailureKind.HARNESS

    return TestFailureKind.UNKNOWN


def module_shadows_stdlib(filename: str) -> bool:
    """True if a generated filename would shadow a stdlib module.

    The sandbox puts the workspace on sys.path so tests can import the module under
    test. A program saved as e.g. ``random.py`` or ``json.py`` would then shadow the
    real stdlib module for both the program and its tests, producing failures that look
    like logic bugs.
    """
    stem = filename[:-3] if filename.endswith(".py") else filename
    return stem in getattr(sys, "stdlib_module_names", frozenset())


def extract_public_api(code: str) -> List[str]:
    """Return signatures of top-level public functions/classes.

    Fed to the test-generation prompt so the LLM asserts against the API that actually
    exists instead of inventing one.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    api: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            try:
                args = ast.unparse(node.args)
            except Exception:
                args = ", ".join(a.arg for a in node.args.args)
            api.append(f"def {node.name}({args})")
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            methods = [n.name for n in node.body
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and not n.name.startswith("_")]
            suffix = f" -> methods: {', '.join(methods)}" if methods else ""
            api.append(f"class {node.name}{suffix}")
    return api


def _reassigns_stdout(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Attribute) and t.attr in ("stdout", "stderr") \
                    and isinstance(t.value, ast.Name) and t.value.id == "sys":
                return True
    return False


# Above this many significant decimal digits, a float literal in a generated test is a
# number the model computed rather than a value a person chose, and its last digits are
# unreliable. Short literals (2.5, 0.1, 3.14159) are deliberate expected values and are
# left alone: if one of those is wrong, the test is wrong in a way worth reporting.
MAX_SAFE_FLOAT_DIGITS = 6


def _significant_digits(value: float) -> int:
    text = repr(abs(value))
    if "e" in text or "E" in text:
        text = f"{abs(value):.17f}"
    return len(text.replace(".", "").lstrip("0").rstrip("0"))


def exact_float_comparisons(tree: ast.AST) -> List[str]:
    """Find assertions comparing a long float literal with == or !=.

    A model writing a test states the expected value as a literal it computed in its
    head, and the last digits are routinely wrong: 1000*(1+0.05/12)**120 is
    1647.00949769028, but a generated test asserted == 1647.009497690821. Exact float
    equality then fails by 5e-10 and the gate blames a program that is correct. Binary
    floating point makes such a literal unreliable even when the arithmetic is right, so
    the comparison is the defect, not the value.

    Only long literals are flagged. `divide(10, 4) == 2.5` is exact and intentional, and
    rejecting it would fail tests that are perfectly good.
    """
    found: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        for cmp_node in ast.walk(node.test):
            if not isinstance(cmp_node, ast.Compare):
                continue
            if not any(isinstance(op, (ast.Eq, ast.NotEq)) for op in cmp_node.ops):
                continue
            for operand in [cmp_node.left, *cmp_node.comparators]:
                if (isinstance(operand, ast.Constant)
                        and isinstance(operand.value, float)
                        and not operand.value.is_integer()
                        and _significant_digits(operand.value) > MAX_SAFE_FLOAT_DIGITS):
                    found.append(repr(operand.value))
    return found


def has_main_guard(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) \
                and test.left.id == "__name__":
            return True
    return False


class StaticCodeValidator:
    BLOCKED_MODULES = BLOCKED_MODULES
    BLOCKED_FUNCS = BLOCKED_FUNCS
    BLOCKED_ATTRS = BLOCKED_ATTRS
    BLOCKED_QUALIFIED_ATTRS = BLOCKED_QUALIFIED_ATTRS

    def _scan(self, tree: ast.AST) -> List[str]:
        issues: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in self.BLOCKED_MODULES:
                        issues.append(f"blocked import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in self.BLOCKED_MODULES:
                    issues.append(f"blocked import-from: {node.module}")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in self.BLOCKED_FUNCS:
                    issues.append(f"blocked call: {func.id}()")
                elif isinstance(func, ast.Attribute):
                    receiver = (func.value.id
                                if isinstance(func.value, ast.Name) else None)
                    if func.attr in self.BLOCKED_ATTRS:
                        issues.append(f"blocked call: .{func.attr}()")
                    elif (receiver, func.attr) in self.BLOCKED_QUALIFIED_ATTRS:
                        issues.append(f"blocked call: {receiver}.{func.attr}()")
        return issues

    def validate(self, code: str, filename: Optional[str] = None) -> ValidationResult:
        if not code or not code.strip():
            return ValidationResult(ok=False, issues=["generated code is empty"])
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return ValidationResult(ok=False, issues=[f"SyntaxError: {e.msg} (line {e.lineno})"])

        # Everything _scan reports is a sandbox-policy objection: the code
        # parsed, so it is not broken. It is recorded as `unsafe` rather than
        # `issues` so the agent can hand the program over instead of spending
        # its repair budget arguing with the task it was given.
        unsafe = self._scan(tree)

        warnings: List[str] = []
        if not has_main_guard(code):
            # Not fatal, but the module gets imported by the test script, so unguarded
            # top-level side effects will run during testing.
            warnings.append("no `if __name__ == \"__main__\":` guard; "
                            "top-level code will execute on import during testing")
        if filename and module_shadows_stdlib(filename):
            warnings.append(f"filename '{filename}' shadows a stdlib module")

        return ValidationResult(ok=not unsafe, issues=[], unsafe=unsafe,
                                warnings=warnings)

    def validate_tests(self, test_code: str, module_stem: str) -> ValidationResult:
        """Validate a generated test script before spending a sandbox run on it."""
        if not test_code or not test_code.strip():
            return ValidationResult(ok=False, issues=["generated test code is empty"])
        try:
            tree = ast.parse(test_code)
        except SyntaxError as e:
            return ValidationResult(ok=False, issues=[f"SyntaxError: {e.msg} (line {e.lineno})"])

        issues = self._scan(tree)

        # Re-importing the module under test to capture its printed output is a recurring
        # LLM failure mode: Python caches modules, so the second import is a no-op, the
        # capture buffer stays empty, and the assertion fails against a correct program.
        # Caught statically so it costs a prompt repair rather than a sandbox run.
        module_imports = 0
        for n in ast.walk(tree):
            if isinstance(n, ast.Import) and any(a.name.split(".")[0] == module_stem for a in n.names):
                module_imports += 1
            elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == module_stem:
                module_imports += 1

        if module_imports > 1:
            issues.append(f"module '{module_stem}' is imported {module_imports} times; "
                          "re-importing is a no-op and captures no output")
        if _reassigns_stdout(tree):
            issues.append("test script reassigns sys.stdout to capture printed output; "
                          "assert on return values instead")

        floats = exact_float_comparisons(tree)
        if floats:
            issues.append(
                f"test compares a long float literal for exact equality "
                f"({', '.join(floats[:3])}); "
                "the literal's last digits are unreliable and binary floating point "
                "makes == wrong even when they are right -- use "
                "math.isclose(actual, expected, rel_tol=1e-9) or round() instead")

        warnings: List[str] = []
        if module_imports == 0:
            warnings.append(f"test script never imports module '{module_stem}'")
        if not any(isinstance(n, ast.Assert) for n in ast.walk(tree)):
            warnings.append("test script contains no assert statements")

        return ValidationResult(ok=not issues, issues=issues, warnings=warnings)


# ---------------------------------------------------------------------------
# languages other than Python
# ---------------------------------------------------------------------------
# Python is parsed with its own parser above. Other languages are compiled by
# the code runner, which reports real syntax errors far better than any check
# here could; this only catches what would waste a compile (an empty reply, a
# Java file with no main method, braces that cannot balance) and what the
# sandbox will not run (the same policy as for Python: no network, no
# spawning programs, no deleting files).

_BLOCKED_SOURCE = {
    "java": [
        (r"\bjava\.net\.", "network access (java.net)"),
        (r"\b(?:ProcessBuilder|Runtime\s*\.\s*getRuntime\s*\(\s*\)\s*\.\s*exec)\b",
         "starting other programs"),
        (r"\bFiles\s*\.\s*(?:delete|deleteIfExists)\s*\(|\.delete\s*\(\s*\)",
         "deleting files"),
        (r"\bSystem\s*\.\s*(?:load|loadLibrary)\s*\(", "loading native code"),
        (r"\bnew\s+Scanner\s*\(\s*System\s*\.\s*in\b", "reading from the keyboard"),
    ],
    "javascript": [
        (r"require\(\s*['\"](?:node:)?(?:child_process|net|http|https|dgram|cluster)['\"]",
         "network or process access"),
        (r"\bfetch\s*\(", "network access (fetch)"),
        (r"\bfs\s*\.\s*(?:rm|rmSync|unlink|unlinkSync|rmdir|rmdirSync)\s*\(",
         "deleting files"),
        (r"require\(\s*['\"](?:node:)?readline['\"]", "reading from the keyboard"),
    ],
    "c": [
        (r"\b(?:system|popen|fork|execv|execl|execvp|ShellExecute)\s*\(",
         "starting other programs"),
        (r"#\s*include\s*<(?:sys/socket|winsock2?|netdb|arpa/inet)\.h>",
         "network access"),
        (r"\b(?:remove|unlink|rmdir)\s*\(", "deleting files"),
        (r"\b(?:scanf|gets|getchar)\s*\(", "reading from the keyboard"),
    ],
}
_BLOCKED_SOURCE["cpp"] = _BLOCKED_SOURCE["c"] + [
    (r"\bstd::cin\b|\bcin\s*>>", "reading from the keyboard"),
    (r"std::filesystem::remove", "deleting files"),
]
_BLOCKED_SOURCE["typescript"] = _BLOCKED_SOURCE["javascript"]


#: Strings and comments, matched left to right in one pass. Separate passes get
#: it wrong both ways round: "http://x" read as a comment start swallows the
#: rest of the line, and a quote inside a comment opens a string.
_LITERALS_AND_COMMENTS = re.compile(
    r'"(?:\\.|[^"\\\n])*"'          # "string"
    r"|'(?:\\.|[^'\\\n])*'"         # 'c' or 'string'
    r"|`(?:\\.|[^`\\])*`"           # `template`
    r"|/\*.*?\*/"                   # /* block */
    r"|//[^\n]*",                   # // line
    re.S)


def _strip_strings_and_comments(code: str) -> str:
    """Source with string literals and comments blanked, for counting braces."""
    return _LITERALS_AND_COMMENTS.sub(
        lambda m: " " if m.group(0).startswith("/") else '""', code)


def validate_source(code: str, language: str) -> ValidationResult:
    """The static check for a program in ``language`` (not Python)."""
    from ...utils.languages import get as get_language

    lang = get_language(language)
    if not code or not code.strip():
        return ValidationResult(ok=False, issues=["generated code is empty"])
    issues: List[str] = []
    bare = _strip_strings_and_comments(code)
    if lang.braces and bare.count("{") != bare.count("}"):
        issues.append(f"unbalanced braces ({bare.count('{')} opening, "
                      f"{bare.count('}')} closing)")
    if lang.key == "java":
        if not re.search(r"\b(?:class|record|enum|interface)\s+\w+", bare):
            issues.append("no class declaration")
        if not re.search(r"\bstatic\s+void\s+main\s*\(", bare):
            issues.append("no `public static void main(String[] args)` method")
    elif lang.key in ("c", "cpp") and not re.search(r"\bint\s+main\s*\(", bare):
        issues.append("no `int main()` function")
    if issues:
        return ValidationResult(ok=False, issues=issues)

    unsafe = [f"blocked: {why}" for pattern, why in _BLOCKED_SOURCE.get(lang.key, [])
              if re.search(pattern, code)]
    return ValidationResult(ok=not unsafe, issues=[], unsafe=unsafe)
