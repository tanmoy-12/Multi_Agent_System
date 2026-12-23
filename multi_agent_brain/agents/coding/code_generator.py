import logging
import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, field_validator

from ...llm.base import LLMProvider
from ...utils.json_parser import parse_and_validate
from .code_validator import extract_public_api
from .prompts import (
    DEFAULT_LANGUAGE_RULE, GENERATE_OTHER_PROMPT, GENERATE_PROMPT, LANGUAGE_RULES,
    REPAIR_OTHER_PROMPT, REPAIR_PROMPT, REPAIR_TESTS_PROMPT, TEACH_RULE_OTHER,
    TEST_PROMPT,
)

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```[\w+-]*\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


def _coerce_code(value):
    """Normalise the `code` field of an LLM payload.

    Small local models return source in several shapes: a plain string, a list of lines,
    or a string still wrapped in markdown fences despite being asked for strict JSON.
    Accepting all three here avoids burning a retry on a payload that is semantically fine.
    """
    if isinstance(value, list):
        value = "\n".join(str(v) for v in value)
    if not isinstance(value, str):
        raise ValueError("code must be a string or list of lines")
    match = _FENCE_RE.match(value)
    if match:
        value = match.group(1)
    return value.replace("\r\n", "\n").strip("\n") + "\n"


def _coerce_filename(value, default: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return default
    name = Path(value.strip().replace("\\", "/")).name
    if not name.endswith(".py"):
        name = f"{Path(name).stem or Path(default).stem}.py"
    return name


class GeneratedCode(BaseModel):
    filename: str = "main.py"
    code: str
    explanation: str = ""

    @field_validator("code", mode="before")
    @classmethod
    def _code(cls, v):
        return _coerce_code(v)

    @field_validator("filename", mode="before")
    @classmethod
    def _filename(cls, v):
        return _coerce_filename(v, "main.py")


class GeneratedSource(BaseModel):
    """Source in a language other than Python: the filename is not forced to .py.

    The agent fixes the extension itself, because for Java the filename is
    dictated by the code (the public class), not by what the model wrote.
    """
    filename: str = ""
    code: str
    explanation: str = ""

    @field_validator("code", mode="before")
    @classmethod
    def _code(cls, v):
        return _coerce_code(v)

    @field_validator("filename", mode="before")
    @classmethod
    def _filename(cls, v):
        if not isinstance(v, str):
            return ""
        return Path(v.strip().replace("\\", "/")).name


class GeneratedTests(BaseModel):
    filename: str = "test_main.py"
    code: str
    explanation: str = ""

    @field_validator("code", mode="before")
    @classmethod
    def _code(cls, v):
        return _coerce_code(v)

    @field_validator("filename", mode="before")
    @classmethod
    def _filename(cls, v):
        return _coerce_filename(v, "test_main.py")


def _format_api(api: List[str]) -> str:
    if not api:
        return ("(none detected - the module exposes no public top-level callables; "
                "test only what the MODULE CODE below actually defines)")
    return "\n".join(f"- {sig}" for sig in api)


#: A fenced block anywhere in the reply, not only as the whole of it.
_ANY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
#: The same, for a fence tagged with any language.
_ANY_TAGGED_FENCE_RE = re.compile(r"```[\w+#.-]*\s*\n(.*?)```", re.DOTALL)

#: What Python source looks like from the outside.
_PYTHON_SHAPE_RE = re.compile(
    r"(?:^|\n)\s*(?:def |class |import |from \w+ import |if __name__)")


def salvage_code(raw: str) -> Optional[str]:
    """The source in a reply that ignored the instruction to return JSON.

    Small local models are asked for ``{"filename": ..., "code": ...}`` and
    frequently answer with a plain fenced block instead. That reply contains
    exactly what was wanted, and discarding it costs the whole task: three
    attempts, three model calls, and a run that ends "Code generation failed
    after retries" having produced nothing. Reading the block is strictly
    better than refusing it, and it is still validated like any other code.
    """
    if not raw:
        return None
    blocks = _ANY_FENCE_RE.findall(raw)
    # The longest block: a reply often shows a short usage example beside the
    # module itself, and the module is the deliverable.
    candidates = sorted((b for b in blocks if b.strip()), key=len, reverse=True)
    for block in candidates:
        if _PYTHON_SHAPE_RE.search(block):
            return block
    if candidates:
        return candidates[0]
    # No fence at all. Only accept it when the whole reply reads as source,
    # so that an apology or a question is not written to a .py file.
    if _PYTHON_SHAPE_RE.search(raw) and "{" not in raw.split("\n", 1)[0]:
        return raw
    return None


def salvage_source(raw: str) -> Optional[str]:
    """``salvage_code`` for any language: the longest fenced block in the reply."""
    if not raw:
        return None
    blocks = [b for b in _ANY_TAGGED_FENCE_RE.findall(raw) if b.strip()]
    if blocks:
        return max(blocks, key=len)
    return None


class CodeGenerator:
    def __init__(self, llm_provider: LLMProvider, max_retries: int = 2):
        self.llm = llm_provider
        self.max_retries = max_retries

    async def _call(self, prompt: str, model_type, label: str, salvage=None):
        salvage = salvage or salvage_code
        last_error: Optional[str] = None
        raw = ""
        for attempt in range(self.max_retries + 1):
            try:
                raw = await self.llm.generate(prompt)
                return parse_and_validate(raw, model_type)
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                logger.warning(f"{label} validation attempt {attempt + 1}/"
                               f"{self.max_retries + 1} failed: {last_error}")
                salvaged = salvage(raw)
                if salvaged:
                    logger.info("%s the reply was not JSON but contained code; "
                                "using it", label)
                    try:
                        return model_type.model_validate({"code": salvaged})
                    except Exception:  # noqa: BLE001 -- fall through and retry
                        pass
        logger.error(f"{label} gave up after {self.max_retries + 1} attempts; "
                     f"last error: {last_error}")
        return None

    async def generate(self, task_description: str,
                       existing_code: Optional[str] = None,
                       error_log: Optional[str] = None) -> Optional[GeneratedCode]:
        existing_section = f"EXISTING CODE (debug/fix this file):\n{existing_code}\n" if existing_code else ""
        error_section = f"LAST EXECUTION ERROR:\n{error_log}\n" if error_log else ""
        prompt = GENERATE_PROMPT.format(
            task_description=task_description,
            existing_section=existing_section,
            error_section=error_section,
        )
        return await self._call(prompt, GeneratedCode, "[CODE_GENERATOR:generate]")

    async def generate_in(self, language, task_description: str,
                          error_log: Optional[str] = None
                          ) -> Optional[GeneratedSource]:
        """A program in ``language`` (a ``utils.languages.Language``)."""
        prompt = GENERATE_OTHER_PROMPT.format(
            language=language.display, ext=language.extension,
            language_rules=LANGUAGE_RULES.get(language.key, DEFAULT_LANGUAGE_RULE),
            teach_rule=TEACH_RULE_OTHER,
            task_description=task_description,
            error_section=(f"LAST ERROR:\n{error_log}\n" if error_log else ""))
        return await self._call(prompt, GeneratedSource,
                                f"[CODE_GENERATOR:generate:{language.key}]",
                                salvage=salvage_source)

    async def repair_in(self, language, code: str, error_log: str,
                        phase: str = "run") -> Optional[GeneratedSource]:
        prompt = REPAIR_OTHER_PROMPT.format(
            language=language.display, ext=language.extension,
            phase="compile" if phase == "compile" else "run",
            language_rules=LANGUAGE_RULES.get(language.key, DEFAULT_LANGUAGE_RULE),
            code=code, error_log=error_log[:4000])
        return await self._call(prompt, GeneratedSource,
                                f"[CODE_GENERATOR:repair:{language.key}]",
                                salvage=salvage_source)

    async def repair(self, code: str, error_log: str, attempt: int,
                     max_attempts: int) -> Optional[GeneratedCode]:
        prompt = REPAIR_PROMPT.format(code=code, error_log=error_log,
                                      attempt=attempt, max_attempts=max_attempts)
        return await self._call(prompt, GeneratedCode, "[CODE_GENERATOR:repair]")

    async def generate_tests(self, task_description: str, code: str,
                             filename: str) -> Optional[GeneratedTests]:
        stem = Path(filename).stem
        prompt = TEST_PROMPT.format(task_description=task_description, module_stem=stem,
                                    code=code, api_section=_format_api(extract_public_api(code)))
        return await self._call(prompt, GeneratedTests, "[CODE_GENERATOR:tests]")

    async def repair_tests(self, task_description: str, code: str, filename: str,
                           test_code: str, test_error_log: str,
                           failure_hint: str = "") -> Optional[GeneratedTests]:
        stem = Path(filename).stem
        prompt = REPAIR_TESTS_PROMPT.format(
            task_description=task_description, module_stem=stem, code=code,
            test_code=test_code, test_error_log=test_error_log,
            api_section=_format_api(extract_public_api(code)),
            failure_hint=failure_hint or "none",
        )
        return await self._call(prompt, GeneratedTests, "[CODE_GENERATOR:repair_tests]")
