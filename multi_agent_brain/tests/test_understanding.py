"""Reading the uploads and understanding the request, before anything is planned.

The run that prompted this: a PDF holding a Python OOP program and its
documentation was uploaded with *"convert it into Java and give me a proper
understanding of how we can do OOP in Java with a summary and conversion to
PDF"*. The planner saw a file name and nothing else, could not tell what "it"
was, and planned a Java *bank account* copied from its own worked example.
Nothing ever read the file, and the coding agent could only write Python.

These tests pin each piece of the repair:

* the file reader gets the program out of the PDF, indentation intact, and
  knows what language it is in;
* the request is restated with "it" resolved, and a restatement that drops a
  language or invents a format is refused;
* the planner sees the files, no task is spent re-reading them, and "convert
  it into Java" is code, not a file conversion;
* the coding agent writes, compiles and runs Java, from the uploaded program;
* the writer documents the Java with Java code fences and the upload as
  material.

No test here talks to Ollama: every model is scripted.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pytest

from multi_agent_brain.agents.deliverables import formats_in_text
from multi_agent_brain.planning.deliverable import classify, is_save_only, CODE
from multi_agent_brain.planning.plan_doctor import doctor, is_read_only
from multi_agent_brain.planning.planner import DraftPlan, DraftTask, LLMPlanner, build_prompt
from multi_agent_brain.planning.heuristic_planner import plan_from_goal
from multi_agent_brain.understanding import (
    Brief, RequestUnderstanding, check_rewrite, combined_program, mask_file_names,
    read_file, read_files,
)
from multi_agent_brain.understanding.file_reader import CodeBlock
from multi_agent_brain.understanding.request import needs_restating
from multi_agent_brain.utils import languages


THE_REQUEST = ("convert it into Java and give me a proper understanding of how we "
               "can do the object oriented programming in Java with a summary and "
               "conversion to PDF")

PYTHON_PROGRAM = '''class Animal:
    """Base class for all animals."""
    def __init__(self, name):
        self.name = name

    def speak(self):
        raise NotImplementedError("Subclasses must implement this method")


class Dog(Animal):
    def speak(self):
        return f"{self.name} says Woof!"


class Cat(Animal):
    def speak(self):
        return f"{self.name} says Meow!"


if __name__ == "__main__":
    print(Dog("Buddy").speak())
    print(Cat("Whiskers").speak())
'''

GUIDE_MARKDOWN = f"""# Object-Oriented Principles in Python

## Overview
The program oo_demo.py demonstrates inheritance and polymorphism with a base
class Animal and two derived classes, Dog and Cat.

## The Dog class
Dog overrides speak:

```python
class Dog(Animal):
    def speak(self):
        return f"{{self.name}} says Woof!"
```

## Appendix: full source

```python
{PYTHON_PROGRAM}```
"""

JAVA_PROGRAM = """class Animal {
    protected final String name;
    Animal(String name) { this.name = name; }
    String speak() { throw new UnsupportedOperationException("override me"); }
}

class Dog extends Animal {
    Dog(String name) { super(name); }
    @Override String speak() { return name + " says Woof!"; }
}

class Cat extends Animal {
    Cat(String name) { super(name); }
    @Override String speak() { return name + " says Meow!"; }
}

public class Main {
    public static void main(String[] args) {
        System.out.println(new Dog("Buddy").speak());
        System.out.println(new Cat("Whiskers").speak());
    }
}
"""

HAS_JAVA = bool(shutil.which("javac") and shutil.which("java"))


def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro) \
        if False else asyncio.run(coro)


@pytest.fixture
def guide_pdf(tmp_path) -> Path:
    """A PDF like the one the person uploaded: prose plus a Python program."""
    from multi_agent_brain.tools.document_export import DocumentExportTool

    result = run(DocumentExportTool().execute({
        "content": GUIDE_MARKDOWN, "format": "pdf",
        "filename": "python_oop_guide.pdf", "output_dir": str(tmp_path)}))
    assert "path" in result, result
    return Path(result["path"])


# ---------------------------------------------------------------------------
# languages
# ---------------------------------------------------------------------------


class TestWhichLanguageARequestWants:

    @pytest.mark.parametrize("text,expected", [
        (THE_REQUEST, "java"),
        ("Convert the Python program from guide.pdf into an equivalent Java program.", "java"),
        ("Write a Python function that checks palindromes", "python"),
        ("Write a function that checks palindromes", "python"),
        ("Port this script to C++", "cpp"),
        ("Rewrite the Java class in Python", "python"),
        ("Translate the code to JavaScript.", "javascript"),
        ("I have the Python program; give me a Java version of it", "java"),
        ("Go through the file and write a script", "python"),
        ("Write code in C# to read a file", "csharp"),
    ])
    def test_the_target_language(self, text, expected):
        assert languages.target_language(text) == expected

    def test_a_file_name_is_not_a_language(self):
        # "guide.py" names a file; "python_oop" is an identifier.
        assert languages.languages_named("summarise python_oop_guide.pdf") == []

    def test_conversion_target(self):
        assert languages.conversion_target("Convert it into Java") == "java"
        assert languages.conversion_target("Convert the report into a PDF") is None
        assert languages.conversion_target("convert it to go faster") is None

    def test_guessing_the_language_of_source(self):
        assert languages.guess_language(PYTHON_PROGRAM) == "python"
        assert languages.guess_language(JAVA_PROGRAM) == "java"
        assert languages.guess_language(
            "#include <iostream>\nint main(){ std::cout << 1; }") == "cpp"
        assert languages.guess_language("Buddy says Woof!\nWhiskers says Meow!") is None

    def test_defined_names(self):
        assert languages.defined_names(PYTHON_PROGRAM)[:3] == ["Animal", "__init__", "speak"]
        assert {"Animal", "Dog", "Cat", "Main", "main"} <= set(
            languages.defined_names(JAVA_PROGRAM))


# ---------------------------------------------------------------------------
# the file reader
# ---------------------------------------------------------------------------


class TestReadingAPdfWithAProgramInIt:

    def test_the_program_comes_out_with_its_indentation(self, guide_pdf):
        digest = read_file(str(guide_pdf))
        assert digest.kind == "document" and digest.doc_type == "pdf"
        assert digest.code_blocks, "no code found in the PDF"
        assert all(b.language == "python" for b in digest.code_blocks)
        program = combined_program(digest.code_blocks)
        # Indentation is syntax in Python; a program without it is not the
        # program.
        assert "    def speak(self):" in program
        assert "        return f\"{self.name} says Woof!\"" in program
        compile(program, "program.py", "exec")

    def test_the_full_listing_is_preferred_over_fragments(self, guide_pdf):
        program = combined_program(read_file(str(guide_pdf)).code_blocks)
        assert program.count("class Dog(Animal):") == 1

    def test_the_facts_say_what_is_in_it(self, guide_pdf):
        facts = read_file(str(guide_pdf)).facts()
        assert "PDF" in facts
        assert "Object-Oriented Principles in Python" in facts
        assert "Python code" in facts
        assert "Animal" in facts and "Dog" in facts

    def test_the_text_carries_the_code_with_indentation(self, guide_pdf):
        digest = read_file(str(guide_pdf))
        assert "```python" in digest.text
        assert "    def __init__(self, name):" in digest.text


class TestReadingOtherKindsOfFile:

    def test_a_word_document_with_code_in_a_monospace_font(self, tmp_path):
        import docx

        document = docx.Document()
        document.add_heading("Loops in Python", level=1)
        document.add_paragraph("Here is the program:")
        for line in ["def count_up(n):", "    for i in range(n):",
                     "        print(i)", "", "count_up(3)"]:
            run_ = document.add_paragraph().add_run(line)
            run_.font.name = "Courier New"
        document.add_paragraph("That is all.")
        path = tmp_path / "loops.docx"
        document.save(path)

        digest = read_file(str(path))
        assert digest.kind == "document" and digest.doc_type == "docx"
        assert digest.title == "Loops in Python"
        assert digest.code_blocks and digest.code_blocks[0].language == "python"
        assert "        print(i)" in digest.code_blocks[0].source

    def test_markdown_with_a_fenced_java_block(self, tmp_path):
        path = tmp_path / "notes.md"
        path.write_text("# Notes\n\nSome text.\n\n```java\n" + JAVA_PROGRAM
                        + "```\n", encoding="utf-8")
        digest = read_file(str(path))
        assert digest.code_blocks[0].language == "java"
        assert "Main" in digest.code_names

    def test_a_source_file_is_code(self, tmp_path):
        path = tmp_path / "zoo.py"
        path.write_text(PYTHON_PROGRAM, encoding="utf-8")
        digest = read_file(str(path))
        assert digest.kind == "code"
        assert digest.code_blocks[0].source == PYTHON_PROGRAM
        assert "Python source file" in digest.facts()

    def test_a_csv_is_data_with_its_shape(self, tmp_path):
        path = tmp_path / "sales.csv"
        path.write_text("region,month,revenue\nNorth,Jan,100\nSouth,Jan,80\n"
                        "North,Feb,120\n", encoding="utf-8")
        digest = read_file(str(path))
        assert digest.kind == "data"
        assert digest.columns == ["region", "month", "revenue"]
        assert digest.rows == 3
        assert "revenue" in digest.facts()

    def test_an_excel_workbook_is_data(self, tmp_path):
        import openpyxl

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Q1"
        sheet.append(["product", "units"])
        sheet.append(["widget", 5])
        path = tmp_path / "q1.xlsx"
        workbook.save(path)
        digest = read_file(str(path))
        assert digest.kind == "data" and digest.columns == ["product", "units"]

    def test_a_missing_file_is_reported_not_raised(self, tmp_path):
        digest = read_file(str(tmp_path / "gone.pdf"))
        assert digest.error and not digest.readable

    def test_an_unsupported_file_is_reported_not_raised(self, tmp_path):
        path = tmp_path / "old.doc"
        path.write_bytes(b"\xd0\xcf\x11\xe0 legacy")
        digest = read_file(str(path))
        assert ".docx" in digest.error


class _FakeVision:
    model = "fake-vision"

    def __init__(self, description="A bar chart of quarterly revenue."):
        self.description = description
        self.calls = 0

    async def probe(self, expect_images: bool):
        from multi_agent_brain.llm.ollama_client import VisionCapability
        return VisionCapability(model=self.model, available=True,
                                supports_images=True)

    async def generate(self, prompt, images=None, **kwargs):
        self.calls += 1
        return self.description


class TestImagesAreLookedAt:

    def _png(self, tmp_path) -> Path:
        from PIL import Image
        path = tmp_path / "chart.png"
        Image.new("RGB", (64, 48), (200, 30, 30)).save(path)
        return path

    def test_an_image_is_described_by_the_vision_model(self, tmp_path):
        vision = _FakeVision()
        digests = run(read_files([str(self._png(tmp_path))], vision_client=vision,
                                 look_at_images=True))
        assert digests[0].kind == "image"
        assert digests[0].description == "A bar chart of quarterly revenue."
        assert "bar chart" in digests[0].facts()
        assert "not read yet" not in digests[0].facts()
        assert vision.calls == 1

    def test_without_the_vision_model_the_image_is_still_listed(self, tmp_path):
        digests = run(read_files([str(self._png(tmp_path))], look_at_images=False))
        assert digests[0].kind == "image" and not digests[0].error
        assert "image" in digests[0].facts()


# ---------------------------------------------------------------------------
# understanding the request
# ---------------------------------------------------------------------------


class TestWhenARequestNeedsRestating:

    def test_files_always(self, guide_pdf):
        assert needs_restating("Do the thing", [read_file(str(guide_pdf))])[0]

    @pytest.mark.parametrize("goal", [
        "convert it into Java", "summarise this", "fix the code",
        "Make a PDF",  # very short
    ])
    def test_vague_requests(self, goal):
        assert needs_restating(goal)[0]

    def test_a_clear_request_is_planned_as_typed(self):
        assert not needs_restating(
            "Write a Python function that checks whether a string is a palindrome")[0]


class TestCheckingTheRestatement:

    def test_a_good_restatement_is_kept(self):
        text, notes = check_rewrite(
            THE_REQUEST,
            "Convert the Python program in python_oop_guide.pdf into Java, then "
            "explain object-oriented programming in Java with a summary, and save "
            "it as a PDF.", ["python_oop_guide.pdf"])
        assert text and "Java" in text and notes == []

    def test_dropping_the_language_discards_it(self):
        text, notes = check_rewrite(
            THE_REQUEST, "Convert the program and write a summary as a PDF.")
        assert text is None and "Java" in notes[0]

    def test_inventing_a_format_discards_it(self):
        text, notes = check_rewrite(
            "Write a function that checks whether a string is a palindrome",
            "Write a Python function that checks palindromes and save it as a PDF.")
        assert text is None and "PDF" in notes[0]

    def test_a_lost_format_is_restored(self):
        text, notes = check_rewrite(
            THE_REQUEST,
            "Convert the Python program in guide.pdf into Java and explain OOP in "
            "Java with a summary.", ["guide.pdf"])
        assert text.endswith("Save it as PDF.")
        assert notes and "pdf" in notes[0]

    def test_an_answer_is_not_a_restatement(self):
        text, _ = check_rewrite(THE_REQUEST, "```java\npublic class Main {}\n```")
        assert text is None

    def test_file_names_do_not_count_as_formats(self):
        assert mask_file_names("the code in guide.pdf", ["guide.pdf"]) == \
            "the code in the uploaded file"


class _ScriptedModel:
    """One scripted reply per call, recording every prompt."""

    model = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: List[str] = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else "{}"
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


GOOD_UNDERSTANDING = {
    "files": [{"name": "python_oop_guide.pdf",
               "summary": "A short guide to OOP in Python with a program "
                          "defining Animal, Dog and Cat."}],
    "request": "Convert the Python program in python_oop_guide.pdf into Java, "
               "then write a guide to object-oriented programming in Java with "
               "a summary, saved as a PDF.",
    "deliverables": ["Java program", "Guide to OOP in Java with a summary (PDF)"],
    "title": "Object-Oriented Programming in Java",
}


class TestUnderstandingTheRequest:

    def test_the_request_is_restated_with_the_file_in_view(self, guide_pdf):
        model = _ScriptedModel(GOOD_UNDERSTANDING)
        files = [read_file(str(guide_pdf))]
        brief = run(RequestUnderstanding(model, mode="auto").understand(
            THE_REQUEST, files))
        assert brief.source == "model" and brief.rewritten
        assert "python_oop_guide.pdf" in brief.request
        assert brief.title == "Object-Oriented Programming in Java"
        assert files[0].summary.startswith("A short guide to OOP")
        # The model saw the program itself, not just the file's name.
        assert "class Dog(Animal):" in model.prompts[0]
        assert THE_REQUEST in model.prompts[0]

    def test_a_failed_call_keeps_the_persons_words(self, guide_pdf):
        model = _ScriptedModel(RuntimeError("ollama is down"))
        brief = run(RequestUnderstanding(model, mode="always").understand(
            THE_REQUEST, [read_file(str(guide_pdf))]))
        assert brief.request == THE_REQUEST and brief.source == "original"

    def test_a_bad_restatement_keeps_the_persons_words(self):
        model = _ScriptedModel({"files": [], "request": "Write a summary.",
                                "deliverables": [], "title": "x"})
        brief = run(RequestUnderstanding(model, mode="always").understand(
            THE_REQUEST))
        assert brief.request == THE_REQUEST
        assert any("Java" in n for n in brief.notes)

    def test_a_clear_request_costs_no_model_call(self):
        model = _ScriptedModel(GOOD_UNDERSTANDING)
        brief = run(RequestUnderstanding(model, mode="auto").understand(
            "Write a Python function that checks whether a string is a palindrome"))
        assert model.prompts == [] and brief.source == "original"

    def test_off_means_off(self):
        model = _ScriptedModel(GOOD_UNDERSTANDING)
        brief = run(RequestUnderstanding(model, mode="off").understand("fix it"))
        assert model.prompts == [] and brief.request == "fix it"


# ---------------------------------------------------------------------------
# planning with what was read
# ---------------------------------------------------------------------------


class TestThePlannerSeesTheFiles:

    def test_the_prompt_carries_the_file_summaries(self):
        prompt = build_prompt(
            "Convert the Python program in guide.pdf into Java.", ["/up/guide.pdf"],
            files_summary="- guide.pdf (PDF): a guide with a Python program.",
            original="convert it into java")
        assert "ALREADY been read" in prompt
        assert "- guide.pdf (PDF): a guide with a Python program." in prompt
        assert "(The user's own words: convert it into java)" in prompt
        assert prompt.rstrip().endswith("(The user's own words: convert it into java)")

    def test_the_coder_is_described_as_multi_language(self):
        prompt = build_prompt("x")
        assert "Java" in prompt and "Converts code" in prompt

    def test_without_files_the_prompt_is_unchanged_in_shape(self):
        prompt = build_prompt("Write a palindrome checker")
        assert "has not uploaded any files" in prompt
        assert "Uploaded files:" not in prompt


class TestConvertingCodeIsCode:

    @pytest.mark.parametrize("text", [
        "Convert the Python program into Java",
        "Convert it into Java",
        "Port the script to C++",
        "Translate the code to JavaScript.",
    ])
    def test_conversion_to_a_language(self, text):
        assert classify(text) == CODE
        assert not is_save_only(text)

    @pytest.mark.parametrize("text", [
        "Convert the report to Word",
        "Convert the documentation to PDF",
        "Generate a PDF from the documentation",
    ])
    def test_conversion_to_a_format_is_still_save_only(self, text):
        assert is_save_only(text)

    def test_the_doctor_keeps_a_conversion_task_on_the_coder(self):
        draft = DraftPlan(tasks=[
            DraftTask("T1", "writing_agent",
                      "Convert the Python program from guide.pdf into Java."),
            DraftTask("T2", "writing_agent",
                      "Write a guide to OOP in Java with a summary. Save it as PDF.",
                      ["T1"]),
        ])
        plan = doctor(draft, THE_REQUEST, ["/up/guide.pdf"],
                      files_read=["guide.pdf"], formats=["pdf"])
        assert [t.agent for t in plan.tasks] == ["coding_agent", "writing_agent"]
        assert plan.tasks[1].exports == ["pdf"]


class TestFileNamesAreNotFormatRequests:

    def test_a_named_input_is_not_a_request(self):
        assert formats_in_text("Convert the Python code in guide.pdf to Java") == []
        assert formats_in_text("read data.xlsx") == []

    def test_an_explicit_save_still_is(self):
        assert formats_in_text("save it as report.pdf") == ["pdf"]
        assert formats_in_text("export to notes.docx") == ["docx"]


class TestNoTaskReReadsAFileThatWasRead:

    def test_reading_only(self):
        assert is_read_only("Extract the Python code from guide.pdf.")
        assert is_read_only("Read the uploaded document")
        assert not is_read_only("Summarise the uploaded contract")
        assert not is_read_only("Find the payment terms in contract.pdf")
        assert not is_read_only("Read page 3 of the PDF")

    def _draft(self):
        return DraftPlan(tasks=[
            DraftTask("T1", "vision_agent", "Extract the Python code from guide.pdf."),
            DraftTask("T2", "coding_agent",
                      "Convert the Python program into Java.", ["T1"]),
            DraftTask("T3", "writing_agent", "Write a guide. Save it as PDF.",
                      ["T1", "T2"]),
        ])

    def test_a_reading_task_is_dropped_when_the_file_was_read(self):
        plan = doctor(self._draft(), THE_REQUEST, ["/up/guide.pdf"],
                      files_read=["guide.pdf"], formats=["pdf"])
        assert [t.agent for t in plan.tasks] == ["coding_agent", "writing_agent"]
        assert plan.tasks[1].depends_on == ["T1"]
        assert any("read before planning" in n for n in plan.notes)

    def test_it_is_kept_when_the_file_was_not_read(self):
        # An image or a scan: the vision agent's own transcription is better.
        plan = doctor(self._draft(), THE_REQUEST, ["/up/scan.png"],
                      files_read=[], formats=["pdf"])
        assert plan.tasks[0].agent == "vision_agent"

    def test_a_question_is_never_dropped(self):
        draft = DraftPlan(tasks=[
            DraftTask("T1", "vision_agent", "Find the payment terms in contract.pdf"),
            DraftTask("T2", "writing_agent", "Write an email about them.", ["T1"]),
        ])
        plan = doctor(draft, "email me the payment terms", ["/up/contract.pdf"],
                      files_read=["contract.pdf"])
        assert plan.tasks[0].agent == "vision_agent"

    def test_the_fallback_planner_converts_without_a_reading_task(self):
        draft = plan_from_goal(GOOD_UNDERSTANDING["request"], ["/up/python_oop_guide.pdf"],
                               files_read=["python_oop_guide.pdf"])
        agents = [t.agent for t in draft.tasks]
        assert "vision_agent" not in agents
        assert agents == ["coding_agent", "writing_agent"]


# ---------------------------------------------------------------------------
# the whole brain
# ---------------------------------------------------------------------------


def _brain(understanding_model, planner_model):
    from multi_agent_brain.main import AgentBrain

    events: List[tuple] = []
    brain = AgentBrain(on_progress=lambda *a: None,
                       on_event=lambda kind, message: events.append((kind, message)),
                       understanding=RequestUnderstanding(understanding_model,
                                                          mode="auto"))
    brain.llm_planner = LLMPlanner(planner_model)
    return brain, events


class TestTheBrainReadsBeforeItPlans:

    def test_the_java_request(self, guide_pdf):
        understanding = _ScriptedModel(GOOD_UNDERSTANDING)
        planner = _ScriptedModel({"tasks": [
            # The planner still reaches for a reading task; the doctor removes it.
            {"id": "T1", "agent": "vision_agent",
             "instruction": "Extract the Python code from python_oop_guide.pdf.",
             "depends_on": []},
            {"id": "T2", "agent": "coding_agent",
             "instruction": "Convert the Python program from python_oop_guide.pdf "
                            "into an equivalent Java program.",
             "depends_on": ["T1"]},
            {"id": "T3", "agent": "writing_agent",
             "instruction": "Write a guide to OOP in Java based on the Java "
                            "program from T2, with a summary.",
             "depends_on": ["T2"]},
        ]})
        brain, events = _brain(understanding, planner)
        plan = run(brain.plan(THE_REQUEST, uploads=[str(guide_pdf)]))

        assert [t.agent_type for t in plan.tasks] == ["coding_agent", "writing_agent"]
        assert plan.tasks[1].input_schema == {"export_format": ["pdf"]}
        # The planner was given the restated request and the file, not "it".
        assert "Uploaded files:" in planner.prompts[0]
        assert "Request: Convert the Python program in python_oop_guide.pdf" \
            in planner.prompts[0]
        understanding_record = plan.dependency_graph["understanding"]
        assert understanding_record["request"] == GOOD_UNDERSTANDING["request"]
        assert understanding_record["files"][0]["code_languages"] == ["python"]
        kinds = [kind for kind, _ in events]
        assert "FILE_READ" in kinds and "REQUEST_UNDERSTOOD" in kinds

        context = brain.run_context()
        entry = context["file_context"][0]
        assert entry["name"] == "python_oop_guide.pdf"
        assert any("class Dog(Animal):" in b["source"] for b in entry["code_blocks"])
        assert context["request_brief"]["title"] == GOOD_UNDERSTANDING["title"]

    def test_no_files_and_a_clear_request_skips_understanding(self):
        understanding = _ScriptedModel(GOOD_UNDERSTANDING)
        planner = _ScriptedModel({"tasks": [
            {"id": "T1", "agent": "coding_agent",
             "instruction": "Write a Python function that checks palindromes.",
             "depends_on": []}]})
        brain, _ = _brain(understanding, planner)
        plan = run(brain.plan(
            "Write a Python function that checks whether a string is a palindrome"))
        assert understanding.prompts == []
        assert [t.agent_type for t in plan.tasks] == ["coding_agent"]
        assert brain.run_context().get("file_context") is None

    def test_the_run_metadata_carries_the_files_to_every_agent(self, guide_pdf):
        from multi_agent_brain.models.execution_plan import ExecutionPlan
        from multi_agent_brain.runtime import build_system

        plan = ExecutionPlan(plan_id="p", user_goal="g", tasks=[],
                             dependency_graph={}, execution_stages=[])
        scheduler, _ = build_system(
            plan, uploaded_files=[str(guide_pdf)],
            run_context={"file_context": [{"name": "x"}],
                         "request_brief": {"request": "r"}})
        metadata = scheduler.executor.run_metadata
        assert metadata["file_context"] == [{"name": "x"}]
        assert metadata["request_brief"] == {"request": "r"}


# ---------------------------------------------------------------------------
# the coding agent, in Java, from the uploaded program
# ---------------------------------------------------------------------------


class _FakeCoder:
    """Stands in for the coding model: scripted JSON replies, prompts recorded."""

    model = "fake-coder"

    def __init__(self, *codes: str, filename: str = "Main.java"):
        self.replies = [json.dumps({"filename": filename, "code": c,
                                    "explanation": "x"}) for c in codes]
        self.prompts: List[str] = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else self.replies_last

    @property
    def replies_last(self):
        return json.dumps({"filename": "Main.java", "code": JAVA_PROGRAM})


def _coding_context(tmp_path, description, file_context=None, goal=THE_REQUEST):
    from multi_agent_brain.scheduler.execution_context import ExecutionContext
    from multi_agent_brain.tools import build_tool_registry

    registry = build_tool_registry(include_mcp=False)
    tools = [registry.get(t) for t in ("file_reader", "file_writer",
                                       "python_executor", "python_test_runner",
                                       "code_runner")]
    metadata: Dict[str, Any] = {}
    if file_context is not None:
        metadata["file_context"] = file_context
    return ExecutionContext(task_id="T1", user_goal=goal,
                            task_description=description, resolved_inputs={},
                            available_tools=tools, metadata=metadata), registry


def _upload_context(guide_pdf) -> List[Dict[str, Any]]:
    return [read_file(str(guide_pdf)).as_context()]


@pytest.mark.skipif(not HAS_JAVA, reason="no JDK on this machine")
class TestTheCoderWritesJava:

    def _agent(self, tmp_path, coder, registry):
        from multi_agent_brain.agents.coding import CodingAgent
        return CodingAgent(llm_provider=coder, tool_registry=registry,
                           workspace_root=tmp_path / "ws")

    def test_it_converts_the_uploaded_program_and_runs_it(self, tmp_path, guide_pdf):
        coder = _FakeCoder(JAVA_PROGRAM)
        context, registry = _coding_context(
            tmp_path, "Convert the Python program from python_oop_guide.pdf into "
                      "an equivalent Java program.", _upload_context(guide_pdf))
        result = run(self._agent(tmp_path, coder, registry).execute(context))

        assert result.status == "success"
        contract = result.metadata["output_contract"]
        assert contract["language"] == "java"
        assert contract["program_file"] == "Main.java"
        assert contract["verification"]["ran_clean"] is True
        assert "Buddy says Woof!" in contract["stdout"]
        assert "```java" in result.output
        # The prompt asked for Java and carried the program out of the PDF.
        assert "Java engineer" in coder.prompts[0]
        assert "    def speak(self):" in coder.prompts[0]
        assert Path(result.artifacts[0]).name == "Main.java"

    def test_a_compile_error_gets_one_repair(self, tmp_path):
        broken = JAVA_PROGRAM.replace('return name + " says Woof!";',
                                      'return name + " says Woof!"')
        coder = _FakeCoder(broken, JAVA_PROGRAM)
        context, registry = _coding_context(tmp_path, "Write a Java program with "
                                            "Animal, Dog and Cat classes.")
        result = run(self._agent(tmp_path, coder, registry).execute(context))
        verification = result.metadata["output_contract"]["verification"]
        assert verification["ran_clean"] is True and verification["repairs"] == 1
        assert "FAILED to compile" in coder.prompts[1]

    def test_a_policy_block_is_delivered_unrun(self, tmp_path):
        spawning = JAVA_PROGRAM.replace(
            "System.out.println(new Dog(\"Buddy\").speak());",
            "new ProcessBuilder(\"calc\").start();")
        coder = _FakeCoder(spawning)
        context, registry = _coding_context(tmp_path, "Write a Java program.")
        result = run(self._agent(tmp_path, coder, registry).execute(context))
        assert result.status == "success"
        verification = result.metadata["output_contract"]["verification"]
        assert verification["kind"] == "policy" and not verification["ran_clean"]
        assert len(coder.prompts) == 1  # no repair spent arguing with policy

    def test_the_file_is_named_after_the_public_class(self, tmp_path):
        coder = _FakeCoder(JAVA_PROGRAM.replace("public class Main",
                                                "public class ZooDemo"),
                           filename="Animals.java")
        context, registry = _coding_context(tmp_path, "Write a Java program.")
        result = run(self._agent(tmp_path, coder, registry).execute(context))
        assert result.metadata["program_file"] == "ZooDemo.java"
        assert result.metadata["output_contract"]["verification"]["ran_clean"]


class TestTheCoderWithoutAToolchain:

    def test_the_code_is_delivered_with_a_note(self, tmp_path, monkeypatch):
        from multi_agent_brain.agents.coding import CodingAgent
        from multi_agent_brain.tools import code_runner

        monkeypatch.setattr(code_runner, "toolchain", lambda runner: None)
        coder = _FakeCoder(JAVA_PROGRAM)
        context, registry = _coding_context(tmp_path, "Write a Java program.")
        agent = CodingAgent(llm_provider=coder, tool_registry=registry,
                            workspace_root=tmp_path / "ws")
        result = run(agent.execute(context))
        assert result.status == "success"
        verification = result.metadata["output_contract"]["verification"]
        assert verification["kind"] == "environment"
        assert "toolchain" in verification["summary"]
        assert "```java" in result.output


class TestTheCoderFixesAnUploadedPythonScript:

    def test_the_upload_is_the_file_to_fix(self, tmp_path):
        from multi_agent_brain.agents.coding import CodingAgent

        script = tmp_path / "buggy.py"
        script.write_text("def add(a, b):\n    return a - b\n\n"
                          "if __name__ == '__main__':\n    print(add(2, 3))\n",
                          encoding="utf-8")
        fixed = ("def add(a, b):\n    return a + b\n\n"
                 "if __name__ == '__main__':\n    print(add(2, 3))\n")
        coder = _FakeCoder(fixed, filename="buggy.py")
        context, registry = _coding_context(
            tmp_path, "Fix the bug in the uploaded script buggy.py so add() adds.",
            [read_file(str(script)).as_context()], goal="fix my script")
        result = run(CodingAgent(llm_provider=coder, tool_registry=registry,
                                 workspace_root=tmp_path / "ws").execute(context))
        assert result.status == "success"
        assert "EXISTING CODE" in coder.prompts[0]
        assert "return a - b" in coder.prompts[0]
        assert result.metadata["stdout"].strip() == "5"


# ---------------------------------------------------------------------------
# the code runner
# ---------------------------------------------------------------------------


class TestTheCodeRunner:

    def test_java_main_class(self):
        from multi_agent_brain.tools.code_runner import java_main_class
        assert java_main_class(JAVA_PROGRAM) == "Main"

    def test_a_path_outside_the_workspace_is_refused(self, tmp_path):
        from multi_agent_brain.tools.code_runner import CodeRunnerTool
        result = run(CodeRunnerTool().execute({"workspace": str(tmp_path),
                                               "file": "../escape.java",
                                               "language": "java"}))
        assert result["error_type"] == "INPUT_ERROR"

    def test_python_is_not_its_job(self, tmp_path):
        from multi_agent_brain.tools.code_runner import CodeRunnerTool
        (tmp_path / "a.py").write_text("print(1)", encoding="utf-8")
        result = run(CodeRunnerTool().execute({"workspace": str(tmp_path),
                                               "file": "a.py",
                                               "language": "python"}))
        assert result.get("unsupported")

    @pytest.mark.skipif(not shutil.which("node"), reason="no Node.js")
    def test_node(self, tmp_path):
        from multi_agent_brain.tools.code_runner import CodeRunnerTool
        (tmp_path / "a.js").write_text("console.log(2 + 3)", encoding="utf-8")
        result = run(CodeRunnerTool().execute({"workspace": str(tmp_path),
                                               "file": "a.js",
                                               "language": "javascript"}))
        assert result["exit_code"] == 0 and result["stdout"].strip() == "5"


class TestTheSourceCheck:

    def test_unbalanced_braces_are_broken(self):
        from multi_agent_brain.agents.coding.code_validator import validate_source
        assert validate_source("class A { void f() { }", "java").is_broken

    def test_java_needs_a_main(self):
        from multi_agent_brain.agents.coding.code_validator import validate_source
        result = validate_source("class A { }", "java")
        assert any("main" in issue for issue in result.issues)

    def test_braces_in_strings_do_not_count(self):
        from multi_agent_brain.agents.coding.code_validator import validate_source
        code = ('public class Main { public static void main(String[] a) '
                '{ System.out.println("{"); } }')
        assert not validate_source(code, "java").is_broken

    def test_network_is_policy_not_breakage(self):
        from multi_agent_brain.agents.coding.code_validator import validate_source
        code = ("import java.net.URL;\npublic class Main { public static void "
                "main(String[] a) throws Exception { new URL(\"http://x\"); } }")
        result = validate_source(code, "java")
        assert not result.is_broken and result.unsafe


# ---------------------------------------------------------------------------
# the writer, from the Java program and the upload
# ---------------------------------------------------------------------------


class TestTheWriterUsesTheUploadAndTheLanguage:

    def test_java_is_fenced_as_java(self):
        from multi_agent_brain.agents.writing import author as authoring
        from multi_agent_brain.agents.writing.findings import Bibliography, Finding

        finding = Finding(task_id="T1", agent_id="coding_agent",
                          kind="python_program", status="success", heading="Main.java",
                          contract={"source_code": JAVA_PROGRAM, "language": "java",
                                    "program_file": "Main.java",
                                    "stdout": "Buddy says Woof!",
                                    "verification": {"ran_clean": True}})
        material = authoring.gather([finding], Bibliography())
        assert material.code[0].language == "java"
        kind = authoring.KINDS["code_documentation"]
        assert "```java" in authoring.appendices(material, kind)
        prompt = authoring.build_prompt("g", "i", kind, 800, material)
        assert "```java" in prompt and "```python" not in prompt

    def test_the_uploaded_file_is_material(self, guide_pdf):
        from multi_agent_brain.agents.writing import author as authoring

        material = authoring.Material()
        entry = read_file(str(guide_pdf)).as_context()
        authoring.add_uploaded_files(material, [entry])
        assert not material.empty
        heading, text, origin = material.texts[0]
        assert heading == "Uploaded file: python_oop_guide.pdf"
        assert origin == "uploaded_file" and "Animal" in text

    def test_an_uploaded_program_is_code_only_when_no_task_wrote_one(self, guide_pdf):
        from multi_agent_brain.agents.writing import author as authoring

        entry = read_file(str(guide_pdf)).as_context()
        program = {"file": "python_oop_guide.pdf", "language": "python",
                   "source": PYTHON_PROGRAM}
        alone = authoring.Material()
        authoring.add_uploaded_files(alone, [entry], programs=[program])
        assert alone.code and alone.code[0].origin == "upload"

        beside = authoring.Material(code=[authoring.CodeFile(
            name="Main.java", source=JAVA_PROGRAM, language="java")])
        authoring.add_uploaded_files(beside, [entry], programs=[program])
        assert [c.name for c in beside.code] == ["Main.java"]


class TestPlanMetadataIsNotEdges:

    def test_the_doctors_notes_are_not_read_as_dependencies(self, caplog):
        from multi_agent_brain.models.execution_plan import (
            ExecutionPlan, TaskExecutionDetail)
        from multi_agent_brain.scheduler.dependency_manager import DependencyManager

        tasks = [TaskExecutionDetail(task_id=t, description=t, agent_type="coding_agent",
                                     dependencies=deps)
                 for t, deps in (("T1", []), ("T2", ["T1"]))]
        plan = ExecutionPlan(
            plan_id="p", user_goal="g", tasks=tasks, execution_stages=[],
            dependency_graph={"edges": [], "planner": "model+doctor",
                              "notes": ["T3: merged T2 into this task"],
                              "understanding": {"request": "r", "files": []}})
        with caplog.at_level("WARNING"):
            manager = DependencyManager(plan)
        assert sorted(manager.graph.edges) == [("T1", "T2")]
        assert "names unknown task" not in caplog.text


class TestWhatKindOfDocumentWasMeant:
    """The restatement keeps requirements but can lose tone; the person's own
    words decide between a walkthrough and a summary."""

    def _kind(self, instruction, goal="", has_code=True, original=""):
        from multi_agent_brain.agents.writing.author import choose_kind
        return choose_kind(instruction, goal, has_code, original=original).name

    def test_summarise_this_is_a_summary_even_with_code_in_the_file(self):
        assert self._kind(
            "Write a summary of the Python code in 'guide.pdf' and convert it into "
            "a Word document.",
            original="summarise this and give me the key points as a word document"
        ) == "summary"

    def test_a_proper_understanding_with_a_summary_is_a_walkthrough(self):
        assert self._kind(
            "Generate a PDF document summarizing the Python and Java code. Write a "
            "summary of object-oriented programming in Java.",
            "Convert the Python code to Java and provide a summary of OOP in Java.",
            original=THE_REQUEST) == "code_documentation"

    def test_a_word_document_is_a_format_not_documentation(self):
        assert self._kind("Write the key points as a Word document.",
                          has_code=True) == "summary"
