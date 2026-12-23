"""The writing agent writes the document that was asked for.

Before this, "write documentation explaining each part of the code and give me
a PDF" produced a PDF whose body was a table of tasks and the sentence "No code
or documentation was generated". These tests hold the new behaviour: the
document is about the subject, the code in it is the real code, citations
point at real sources, and when authoring cannot produce something acceptable
the agent still hands over a document rather than nothing.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from multi_agent_brain.agents.writing import author as A
from multi_agent_brain.agents.writing.findings import (Finding,
                                                       build_bibliography,
                                                       findings_from_inputs)
from multi_agent_brain.agents.writing.writing_agent import WritingAgent
from multi_agent_brain.scheduler.execution_context import ExecutionContext

PROGRAM = '''from abc import ABC, abstractmethod


class Animal(ABC):
    def __init__(self, name):
        self.name = name

    @abstractmethod
    def speak(self):
        ...


class Dog(Animal):
    def speak(self):
        return "Woof"


def main():
    print(Dog("Rex").speak())


if __name__ == "__main__":
    main()
'''

OOP_GOAL = ("Write a code to explain object oriented principles in python & "
            "also write a documentation explaining each content & generate a "
            "pdf")


def _coding_record(task_id="T1", program=PROGRAM, stdout="Woof"):
    return {
        "task_id": task_id, "status": "success", "agent_id": "coding_agent",
        "output": "done", "artifacts": [f"/ws/{task_id}/oop.py"],
        "output_contract": {
            "version": "1.0", "kind": "python_program",
            "producer": "coding_agent", "program_file": "oop.py",
            "source_code": program, "stdout": stdout, "exit_code": 0,
            "public_api": ["class Animal", "class Dog"], "tests": {},
        },
    }


def _research_record(task_id="T1"):
    return {
        "task_id": task_id, "status": "success", "agent_id": "research_agent",
        "output": "Batteries improved [1].",
        "output_contract": {
            "version": "1.0", "kind": "research", "producer": "research_agent",
            "question": "What changed in batteries?",
            "answer": "Solid-state cells reached 500 Wh/kg [1]. Costs fell [2].",
            "citations": [1, 2],
            "sources": [
                {"number": 1, "title": "Battery paper", "url": "https://a.example/1"},
                {"number": 2, "title": "Cost study", "url": "https://b.example/2"},
            ],
        },
    }


class Scripted:
    """A text client that returns queued replies and records the prompts."""

    model = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if not self.replies:
            raise AssertionError("more model calls than were queued")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


GOOD_DOC = """Sure! Here is the documentation you asked for.

# Object-Oriented Principles in Python

## Overview

This program shows abstraction and inheritance with an `Animal` base class and
a `Dog` subclass. Abstraction means the base class declares what every animal
can do without saying how. Inheritance means `Dog` reuses everything `Animal`
defines and fills in the missing piece.

## Abstraction

`Animal` is an abstract base class. Its `speak` method is abstract:

```python
    @abstractmethod
    def speak(self):
        ...
```

Any subclass must implement it, so an `Animal` can never be created directly,
which is exactly the guarantee abstraction gives you.

## Inheritance

`Dog` inherits from `Animal` and implements `speak`, returning "Woof". It gets
the `__init__` method and the `name` attribute for free.

## Why this design helps

Because `Animal` fixes the interface, code that works with animals can call
`speak` on any of them without knowing which kind it has. Adding a `Cat` later
means writing one new class with one method; nothing that already uses
animals has to change. That is the practical payoff of combining abstraction
with inheritance: new behaviour arrives by extension, not by editing code that
already works and is already tested.

## How to run it

Run `python oop.py`. It creates a dog named Rex and prints what it says.

I hope this helps!
"""


# ---------------------------------------------------------------------------
# choosing what to write
# ---------------------------------------------------------------------------


class TestChoosingTheKindOfDocument:

    @pytest.mark.parametrize("instruction,has_code,kind", [
        ("Write documentation explaining the program from T1", True,
         "code_documentation"),
        ("Explain each part of the code", True, "code_documentation"),
        ("Write a blog post about remote work", False, "article"),
        ("Write an email to my team about the deadline", False, "email"),
        ("Write a report on the battery findings", False, "report"),
        ("Summarise the findings", False, "summary"),
        ("Write a tutorial on Python decorators", False, "tutorial"),
        ("Explain the difference between TCP and UDP", False, "tutorial"),
        ("Write an essay on free will", False, "essay"),
        ("Write a README for the project", False, "readme"),
        ("Write something", False, "document"),
    ])
    def test_the_kind_follows_the_request(self, instruction, has_code, kind):
        assert A.choose_kind(instruction, "", has_code).name == kind

    def test_an_email_has_no_title(self):
        assert A.KINDS["email"].titled is False

    @pytest.mark.parametrize("text,expected", [
        ("Write a 1500 word essay", 1500),
        ("Write a detailed tutorial", int(A.KINDS["tutorial"].words * 1.5)),
        ("Write a short summary", max(120, int(A.KINDS["summary"].words * 0.5))),
    ])
    def test_the_length_follows_the_request(self, text, expected):
        kind = A.choose_kind(text, "", False)
        assert A.target_words(kind, text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("Write a status report on the run", True),
        ("Give me a progress report", True),
        ("Summarise the run", True),
        ("Write a report on solid-state batteries", False),
        ("Write documentation for the code", False),
    ])
    def test_only_a_report_on_the_run_goes_to_the_reporter(self, text,
                                                           expected):
        assert A.wants_status_report(text) is expected

    @pytest.mark.parametrize("goal,title", [
        (OOP_GOAL, "Object Oriented Principles in Python"),
        ("Write a blog post about the benefits of remote work",
         "The Benefits of Remote Work"),
        ("Explain the difference between TCP and UDP",
         "Difference Between TCP and UDP"),
    ])
    def test_the_fallback_title_names_the_subject(self, goal, title):
        assert A.subject_title(goal) == title


# ---------------------------------------------------------------------------
# the material
# ---------------------------------------------------------------------------


class TestGatheringTheMaterial:

    def test_the_real_source_code_is_taken_from_the_contract(self):
        findings = findings_from_inputs({"upstream": {"T1": _coding_record()}})
        material = A.gather(findings, build_bibliography(findings))
        assert len(material.code) == 1
        assert material.code[0].source == PROGRAM
        assert material.code[0].output == "Woof"
        assert material.code[0].name == "oop.py"

    def test_research_brings_its_numbered_sources(self):
        findings = findings_from_inputs({"upstream": {"T1": _research_record()}})
        material = A.gather(findings, build_bibliography(findings))
        assert len(material.references) == 2
        assert "500 Wh/kg" in material.texts[0][1]

    def test_a_failed_task_becomes_a_caveat_not_material(self):
        record = _coding_record()
        record["status"] = "failed"
        record["error"] = "the model timed out"
        findings = findings_from_inputs({"upstream": {"T1": record}})
        material = A.gather(findings, build_bibliography(findings))
        assert material.empty
        assert "timed out" in material.caveats[0]

    def test_the_material_block_holds_the_code_and_its_output(self):
        findings = findings_from_inputs({"upstream": {"T1": _coding_record()}})
        material = A.gather(findings, build_bibliography(findings))
        prompt = A.build_prompt(OOP_GOAL, "Document it", A.KINDS[
            "code_documentation"], 800, material)
        assert "class Dog(Animal):" in prompt
        assert "Woof" in prompt
        assert "do not invent functions" in prompt

    def test_no_material_means_writing_from_knowledge(self):
        prompt = A.build_prompt("Explain TCP vs UDP", "Explain TCP vs UDP",
                                A.KINDS["tutorial"], 800, A.Material())
        assert "write it from your own knowledge" in prompt
        assert "MATERIAL" not in prompt.split("HOW TO WRITE IT")[0]


# ---------------------------------------------------------------------------
# cleaning and checking a draft
# ---------------------------------------------------------------------------


class TestCleaningADraft:

    def test_the_preamble_and_signoff_are_removed(self):
        text = A.clean(GOOD_DOC, A.KINDS["code_documentation"], "x")
        assert text.startswith("# Object-Oriented Principles in Python")
        assert "Sure!" not in text
        assert "I hope this helps" not in text

    def test_a_missing_title_is_added(self):
        text = A.clean("## Overview\n\nBody.", A.KINDS["document"], "X")
        assert text.startswith("# Overview")
        text = A.clean("Body only.", A.KINDS["document"], "My Title")
        assert text.startswith("# My Title")

    def test_a_reply_wrapped_in_a_fence_is_unwrapped(self):
        text = A.clean("```markdown\n# T\n\nBody.\n```", A.KINDS["document"],
                       "x")
        assert text == "# T\n\nBody."

    def test_an_unclosed_code_block_is_closed(self):
        text = A.clean("# T\n\n```python\nx = 1", A.KINDS["document"], "x")
        assert text.count("```") == 2

    def test_heading_underlines_are_removed(self):
        text = A.clean("# T\n=====\n\n## A\n-----\n\nBody\n\n---\n\nMore",
                       A.KINDS["document"], "x")
        assert "=====" not in text
        assert "## A\n\nBody" in text
        assert "\n---\n" in text          # a real rule survives

    def test_an_email_keeps_its_subject_line(self):
        text = A.clean("Subject: Deadline moved\n\nHi team,\n\nBody.",
                       A.KINDS["email"], "x")
        assert text.startswith("Subject: Deadline moved")

    def test_a_citation_to_no_source_is_removed(self):
        assert A.strip_bad_citations("Fact [1]. Other [7].", 2) == \
            "Fact [1]. Other."
        assert A.strip_bad_citations("Fact [1, 2].", 2) == "Fact [1, 2]."
        assert A.strip_bad_citations("Fact [1].", 0) == "Fact."

    def test_a_short_draft_is_rejected(self):
        problems = A.problems_with("# T\n\nToo short.",
                                   A.KINDS["document"], 900, A.Material())
        assert any("words long" in p for p in problems)

    def test_a_refusal_is_rejected(self):
        problems = A.problems_with("I'm sorry, I cannot help " + "x " * 200,
                                   A.KINDS["document"], 300, A.Material())
        assert "it is a refusal" in problems

    def test_documentation_that_never_mentions_the_code_is_rejected(self):
        material = A.Material(code=[A.CodeFile("oop.py", PROGRAM)])
        generic = "# OOP\n\n" + "Objects are useful in many ways. " * 60
        problems = A.problems_with(generic, A.KINDS["code_documentation"],
                                   800, material)
        assert any("never mentions" in p for p in problems)
        specific = generic + " The Dog class overrides speak."
        assert not A.problems_with(specific, A.KINDS["code_documentation"],
                                   800, material)


class TestThePastedParts:

    def test_the_full_source_and_its_output_are_appended_verbatim(self):
        material = A.Material(code=[A.CodeFile("oop.py", PROGRAM, "Woof")])
        extra = A.appendices(material, A.KINDS["code_documentation"])
        assert PROGRAM.rstrip() in extra
        assert "Output when run" in extra and "Woof" in extra

    def test_code_that_did_not_run_says_so(self):
        material = A.Material(code=[A.CodeFile("oop.py", PROGRAM, ran=False,
                                               note="needs requests")])
        assert "does not run cleanly yet: needs requests" in A.appendices(
            material, A.KINDS["code_documentation"])

    def test_the_references_are_the_real_sources(self):
        material = A.Material(references=["Battery paper", "Cost study"])
        extra = A.appendices(material, A.KINDS["report"])
        assert "1. Battery paper" in extra and "2. Cost study" in extra

    def test_an_email_gets_no_code_appendix(self):
        material = A.Material(code=[A.CodeFile("x.py", "print(1)")])
        assert "Appendix" not in A.appendices(material, A.KINDS["email"])


# ---------------------------------------------------------------------------
# writing it
# ---------------------------------------------------------------------------


class TestAuthoring:

    def test_a_good_draft_is_accepted_with_the_code_appended(self):
        material = A.Material(code=[A.CodeFile("oop.py", PROGRAM, "Woof")])
        out = asyncio.run(A.author(Scripted(GOOD_DOC), goal=OOP_GOAL,
                                   instruction="Document the code",
                                   title="X", material=material, num_ctx=8192))
        assert out is not None
        assert out.title == "Object-Oriented Principles in Python"
        assert out.kind == "code_documentation"
        assert PROGRAM.rstrip() in out.markdown
        assert out.model_calls == 1

    def test_a_bad_first_draft_is_retried_once(self):
        material = A.Material(code=[A.CodeFile("oop.py", PROGRAM, "Woof")])
        client = Scripted("# T\n\nToo short.", GOOD_DOC)
        out = asyncio.run(A.author(client, goal=OOP_GOAL, instruction="Doc",
                                   title="X", material=material, num_ctx=8192))
        assert out is not None and out.model_calls == 2
        assert "rejected because" in client.prompts[1]

    def test_two_bad_drafts_give_none_so_the_reporter_takes_over(self):
        material = A.Material(code=[A.CodeFile("oop.py", PROGRAM)])
        out = asyncio.run(A.author(Scripted("too short", "still short"),
                                   goal=OOP_GOAL, instruction="Doc",
                                   title="X", material=material, num_ctx=8192))
        assert out is None

    def test_a_dead_model_gives_none_not_an_exception(self):
        out = asyncio.run(A.author(Scripted(ConnectionError("down")),
                                   goal="x", instruction="x", title="X",
                                   material=A.Material(), num_ctx=8192))
        assert out is None


# ---------------------------------------------------------------------------
# the writing agent, end to end
# ---------------------------------------------------------------------------


def _context(upstream, *, description, goal, exports=None, tools=None):
    inputs = {"upstream": upstream} if upstream else {}
    if exports:
        inputs["export_format"] = exports
    return ExecutionContext(task_id="T2", user_goal=goal,
                            task_description=description,
                            resolved_inputs=inputs,
                            available_tools=list(tools or []), metadata={})


class TestTheWritingAgentAuthors:

    def test_the_oop_run_now_produces_the_documentation(self, tmp_path):
        agent = WritingAgent(text_client=Scripted(GOOD_DOC), mode="standard",
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {"T1": _coding_record()},
            description="Write documentation explaining the program from T1",
            goal=OOP_GOAL)))
        assert result.status == "success"
        doc = result.output
        assert doc.startswith("# Object-Oriented Principles in Python")
        assert "class Dog(Animal):" in doc
        # none of the reporter's run bookkeeping
        for phrase in ("What was done", "How this document was produced",
                       "tasks completed", "Nothing to report"):
            assert phrase not in doc
        contract = result.metadata["output_contract"]
        assert contract["kind"] == "report"
        assert contract["mode"] == "authored"
        assert Path(contract["document_path"]).read_text(encoding="utf-8") == doc

    def test_the_pdf_is_exported_with_the_code_indented(self, tmp_path):
        from multi_agent_brain.tools.document_export import DocumentExportTool
        import pymupdf

        agent = WritingAgent(text_client=Scripted(GOOD_DOC), mode="standard",
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {"T1": _coding_record()},
            description="Write documentation for T1. Save it as a PDF.",
            goal=OOP_GOAL, exports=["pdf"], tools=[DocumentExportTool()])))
        exported = result.metadata["output_contract"]["exported_paths"]
        assert len(exported) == 1 and exported[0].endswith(".pdf")
        text = "".join(page.get_text() for page in pymupdf.open(exported[0]))
        assert "Object-Oriented Principles in Python" in text
        # the appended source keeps its indentation in the PDF
        assert "    def speak(self):" in text

    def test_no_upstream_means_writing_from_knowledge(self, tmp_path):
        blog = ("# Why Remote Work Works\n\n" +
                "Remote work saves commuting time and widens hiring. " * 30)
        agent = WritingAgent(text_client=Scripted(blog), mode="standard",
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {}, description="Write a blog post about remote work",
            goal="Write a blog post about remote work")))
        assert result.status == "success"
        assert result.output.startswith("# Why Remote Work Works")
        contract = result.metadata["output_contract"]
        assert contract["from_knowledge"] is True
        assert any("general knowledge" in w for w in contract["warnings"])

    def test_research_citations_survive_and_get_a_reference_list(self,
                                                                 tmp_path):
        report = ("# Battery Advances\n\n## Summary\n\n" +
                  "Solid-state cells reached 500 Wh/kg [1] and costs fell [2]. "
                  * 20 + "A made-up claim [9].")
        agent = WritingAgent(text_client=Scripted(report), mode="standard",
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {"T1": _research_record()},
            description="Write a report on the battery findings from T1",
            goal="Research batteries and write a report")))
        doc = result.output
        assert "[1]" in doc and "[2]" in doc
        assert "[9]" not in doc
        assert "## References" in doc
        assert "Battery paper" in doc

    def test_a_status_report_still_goes_to_the_reporter(self, tmp_path):
        client = Scripted()   # the reporter in plain mode makes no call
        agent = WritingAgent(text_client=client, mode="plain",
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {"T1": _coding_record()}, description="Write a status report",
            goal="Write a status report on the run")))
        assert result.metadata["output_contract"].get("mode") != "authored"
        assert client.prompts == []

    def test_when_authoring_fails_the_reporter_still_delivers(self, tmp_path):
        # Two unacceptable drafts, then the reporter's own calls fail too: the
        # person must still get a document.
        client = Scripted("short", "short", ConnectionError("down"),
                          ConnectionError("down"))
        agent = WritingAgent(text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {"T1": _coding_record()},
            description="Write documentation for the program from T1",
            goal=OOP_GOAL)))
        assert result.status == "success"
        assert result.output.strip()
        assert result.metadata["output_contract"].get("mode") != "authored"

    def test_authoring_can_be_switched_off(self, tmp_path):
        client = Scripted()
        agent = WritingAgent(text_client=client, mode="plain", authoring=False,
                             output_dir=str(tmp_path))
        result = asyncio.run(agent.execute(_context(
            {"T1": _coding_record()}, description="Write documentation",
            goal=OOP_GOAL)))
        assert result.metadata["output_contract"].get("mode") != "authored"


class TestCodeThatDoesNotRunIsNeverPresentedAsWorking:
    """A program that printed three lines and then crashed was documented with
    an "Example output" section and no mention of the crash. Output shown
    without the failure reads as a working demo."""

    def _failed_record(self):
        record = _coding_record(stdout="Deposited 500. New balance: 1500")
        record["output_contract"]["verification"] = {
            "kind": "code", "ran_clean": False,
            "summary": "AttributeError: 'InvestmentAccount' object has no "
                       "attribute '_InvestmentAccount__balance'"}
        return record

    def test_the_material_tells_the_model_it_failed(self):
        findings = findings_from_inputs({"upstream": {"T1": self._failed_record()}})
        material = A.gather(findings, build_bibliography(findings))
        assert material.code[0].ran is False
        prompt = A.build_prompt(OOP_GOAL, "Doc", A.KINDS["code_documentation"],
                                800, material)
        assert "does NOT run cleanly" in prompt
        assert "before it failed" in prompt

    def test_the_appendix_states_the_failure_even_with_output(self):
        findings = findings_from_inputs({"upstream": {"T1": self._failed_record()}})
        material = A.gather(findings, build_bibliography(findings))
        extra = A.appendices(material, A.KINDS["code_documentation"])
        assert "Output when run, before it failed" in extra
        assert "does not run cleanly yet" in extra
        assert "AttributeError" in extra

    def test_code_the_sandbox_refused_is_not_called_working(self):
        record = _coding_record(stdout="")
        record["output_contract"]["verification"] = {
            "kind": "policy", "ran_clean": False,
            "summary": "this sandbox does not run requests"}
        findings = findings_from_inputs({"upstream": {"T1": record}})
        material = A.gather(findings, build_bibliography(findings))
        assert material.code[0].ran is False
        assert "does not run requests" in A.appendices(
            material, A.KINDS["code_documentation"])
