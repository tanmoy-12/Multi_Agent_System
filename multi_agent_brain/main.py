import os
# Define absolute paths based on the script's actual location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

import asyncio
import argparse
import logging
import sys
import os
from typing import List, Optional
import networkx as nx

# Add parent directory to path to allow absolute imports when running as script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from multi_agent_brain.config import settings
from multi_agent_brain.models.task import Task
from multi_agent_brain.models.dependency import DependencyEdge
from multi_agent_brain.models.execution_plan import ExecutionPlan, TaskExecutionDetail
from multi_agent_brain.dependency.graph_builder import GraphBuilder
from multi_agent_brain.dependency.graph_validator import GraphValidator
from multi_agent_brain.planning.execution_planner import ExecutionPlanner
from multi_agent_brain.planning.agent_selector import (
    AgentSelector, timeout_for, tools_for,
)
from multi_agent_brain.agents.capabilities import agents_that_write_documents
from multi_agent_brain.agents.deliverables import asks_for_a_file
from multi_agent_brain.planning.planner import LLMPlanner, DraftPlan
from multi_agent_brain.planning.plan_doctor import doctor
from multi_agent_brain.planning.heuristic_planner import plan_from_goal
from multi_agent_brain.planning.deliverable import document_formats
from multi_agent_brain.understanding import (
    Brief, FileDigest, RequestUnderstanding, mask_file_names, read_files,
)
from multi_agent_brain.utils.logger import setup_logger

logger = setup_logger()


def _is_the_handover(agent: str, task, user_goal: str) -> bool:
    """Whether this is the task that hands the person their file.

    Only a task that produces a document qualifies, and only on an agent that
    can write one. A research task set to run regardless would search the web
    with nothing to search for; the writing agent, given a run that went wrong,
    writes down what went wrong -- which is the thing worth having.
    """
    if agent not in agents_that_write_documents():
        return False
    return asks_for_a_file(getattr(task, "description", "") or "",
                           getattr(task, "expected_output", "") or "",
                           user_goal or "")

#: What each agent is asked for, in words the capability gate recognises. The
#: planner no longer guesses capabilities -- it names the agent, and these are
#: read from that choice -- so a code task can never again be labelled
#: ``text_generation`` and routed to the writer on the strength of the label.
_CAPABILITY_FOR = {
    "coding_agent": ["code_generation"],
    "writing_agent": ["writing"],
    "research_agent": ["web_research"],
    "reasoning_agent": ["reasoning"],
    "data_analysis_agent": ["data_analysis"],
    "vision_agent": ["document_understanding"],
}

#: Attempts per task. Coding and writing repair their own output internally,
#: so a second full attempt repeats several minutes of CPU work to get the
#: same answer; research talks to the network, where a retry genuinely helps.
_RETRIES_FOR = {"coding_agent": 1, "writing_agent": 1, "research_agent": 2,
                "reasoning_agent": 1, "data_analysis_agent": 1,
                "vision_agent": 1}


class AgentBrain:
    def __init__(self, on_progress=None, on_event=None, *,
                 understanding: Optional[RequestUnderstanding] = None,
                 vision_client=None):
        """``on_progress(step, total, message)`` is called at each planning stage.

        The stages used to be printed directly. A live UI needs the same milestones
        without parsing stdout, and reimplementing the sequence in the UI would mean
        two copies of the pipeline that drift apart. The callback defaults to the
        printing the command line always did, so running this as a script is
        unchanged.

        ``on_event(kind, message)`` reports what the brain found along the way --
        each file it read, the request as it understood it -- so the screen can
        show the person what the plan was made from.
        """
        self._on_progress = on_progress
        self._on_event = on_event
        # One model call plans the whole goal. The old pipeline -- free-form
        # decomposition, sentence embeddings, then one model call per *pair* of
        # tasks to guess dependencies -- is kept importable for its tests but no
        # longer runs: it loaded a 400 MB embedding model and made n(n-1)/2
        # model calls to arrive at plans that sent code to the writer.
        self.llm_planner = LLMPlanner()
        # Before that call: read the uploads, then restate the request with
        # their contents in view. See understanding/.
        self.understanding = understanding or RequestUnderstanding()
        self._vision_client = vision_client
        self.graph_builder = GraphBuilder()
        self.validator = GraphValidator()
        self.planner = ExecutionPlanner()
        #: How the last plan was made: "model", "model+doctor", "heuristic"...
        self.last_plan_source = ""
        self.last_plan_notes: List[str] = []
        #: What the last plan was made from: the files as read, and the request
        #: as understood. The runner hands both to every agent in the run.
        self.last_files: List[FileDigest] = []
        self.last_brief: Optional[Brief] = None

    def _progress(self, step: int, total: int, message: str):
        if self._on_progress is not None:
            self._on_progress(step, total, message)
        else:
            print(f"[{step}/{total}] {message}")

    def _event(self, kind: str, message: str) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, message)
            except Exception:  # noqa: BLE001 - a display hook never stops planning
                logger.debug("on_event hook failed", exc_info=True)
        elif self._on_progress is None:
            print(f"  {kind}: {message}")

    def run_context(self) -> dict:
        """What every agent in the run is given: the files and the request."""
        from multi_agent_brain.config import settings
        context: dict = {}
        if self.last_files:
            context["file_context"] = [
                digest.as_context(text_cap=max(settings.FILE_CONTEXT_CHARS * 3,
                                               30_000))
                for digest in self.last_files]
        if self.last_brief is not None:
            context["request_brief"] = self.last_brief.as_context()
        return context

    async def plan(self, user_goal: str,
                   uploads: Optional[List[str]] = None) -> ExecutionPlan:
        uploads = list(uploads or [])
        if self._on_progress is None:
            print("\n========================================")
            print("MULTI-AGENT BRAIN")
            print("========================================\n")

        total = 6 if uploads else 5
        step = 0

        def next_step(message: str) -> None:
            nonlocal step
            step += 1
            self._progress(step, total, message)

        # 1. Read what was handed over, before deciding anything about it. The
        #    planner used to see "report.pdf" and nothing else, and filled the
        #    gap with whatever it had seen last.
        files: List[FileDigest] = []
        if uploads:
            next_step(f"Reading {len(uploads)} uploaded file(s)...")
            files = await read_files(
                uploads, vision_client=self._vision_client,
                on_file=lambda d: self._event("FILE_READ",
                                              f"{d.name}: {d.facts()}"))
        self.last_files = files

        # 2. Understand the request: resolve "it" and "this" against the files,
        #    keep every requirement, summarise each file.
        if self.understanding.will_restate(user_goal, files):
            next_step(f"Understanding the request with "
                      f"{self.understanding.model}...")
        else:
            next_step("The request is clear; planning it as typed...")
        brief = await self.understanding.understand(user_goal, files)
        self.last_brief = brief
        if brief.rewritten:
            self._event("REQUEST_UNDERSTOOD", brief.request)
        for digest in files:
            if digest.summary:
                self._event("FILE_SUMMARY", f"{digest.name}: {digest.summary}")
        for note in brief.notes:
            logger.info(f"[UNDERSTAND] {note}")

        # 3. The model proposes: which agents, what each does, what each needs.
        next_step(f"Planning with {self.llm_planner.model}...")
        files_read = [d.name for d in files if d.has_text_layer]
        draft: Optional[DraftPlan] = await self.llm_planner.plan(
            brief.request, uploads,
            files_summary=brief.files_for_planner() if files else "",
            original=user_goal if brief.rewritten else "")
        if draft is None:
            # No model, or nothing usable from it twice running. The goal's own
            # wording still says what kind of work it asks for, and a plan built
            # from that is better than no run at all.
            logger.warning("[BRAIN] the planning model gave no usable plan; "
                           "planning from the goal's wording instead")
            draft = plan_from_goal(brief.request, uploads, files_read=files_read)

        # 4. Deterministic repairs for every way the planner has been wrong.
        #    The formats come from the person's own words as well as the
        #    restatement, with uploaded file names masked so "the program in
        #    guide.pdf" is not read as a request for a PDF.
        next_step("Checking the plan...")
        names = [d.name for d in files] + [os.path.basename(str(u))
                                           for u in uploads]
        formats: List[str] = []
        for text in (user_goal, brief.request):
            for fmt in document_formats(mask_file_names(text, names)):
                if fmt not in formats:
                    formats.append(fmt)
        draft = doctor(draft, brief.request, uploads, files_read=files_read,
                       formats=formats)
        self.last_plan_source = draft.source
        self.last_plan_notes = list(draft.notes)
        for note in draft.notes:
            logger.info(f"[PLAN_DOCTOR] {note}")

        # 5. Order.
        next_step("Ordering the tasks...")
        tasks = [Task(task_id=t.id, description=t.instruction,
                      expected_output="", priority="high")
                 for t in draft.tasks]
        edges = [DependencyEdge(from_task=dep, to_task=t.id,
                                reason="declared by the plan", confidence=1.0,
                                score=1.0)
                 for t in draft.tasks for dep in t.depends_on]
        graph = self.graph_builder.build_graph(tasks, edges)
        if not self.validator.validate(graph):
            # The doctor already drops backward edges, so this is a guard
            # against a bug there rather than an expected path.
            graph = await self.validator.repair_cycles(graph)
        stages = self.planner.generate_stages(graph)

        # 6. Everything the scheduler needs, read from the chosen agent.
        next_step("Assigning agents and tools...")
        final_writer = next((t.id for t in reversed(draft.tasks)
                             if t.agent == "writing_agent"), None)
        plan_tasks = []
        for draft_task, task in zip(draft.tasks, tasks):
            agent = draft_task.agent
            input_schema = None
            if draft_task.exports:
                # Stated outright, so the writing agent does not have to infer
                # the format from a sentence -- which is where "generate a PDF"
                # used to be missed when it sat in the goal but not the task.
                input_schema = {"export_format": list(draft_task.exports)}
            plan_tasks.append(TaskExecutionDetail(
                task_id=task.task_id,
                description=draft_task.instruction,
                agent_type=agent,
                dependencies=list(draft_task.depends_on),
                outputs=[],
                required_capabilities=list(_CAPABILITY_FOR.get(agent, [])),
                required_tools=tools_for(agent, task, user_goal),
                input_schema=input_schema,
                priority="high",
                timeout=timeout_for(agent),
                max_retries=_RETRIES_FOR.get(agent, 1),
                # Only the final writing task runs regardless of what failed
                # before it. It writes up whatever did succeed -- a partial
                # document is worth more than none. Marking an *earlier*
                # writing task this way, as the old brain did, ran it before
                # it had anything to write about.
                always_run=(task.task_id == final_writer
                            and len(draft.tasks) > 1),
            ))

        plan = ExecutionPlan(
            plan_id="plan_001", user_goal=user_goal,
            tasks=plan_tasks,
            dependency_graph={"edges": [e.model_dump(by_alias=True)
                                        for e in edges],
                              "planner": draft.source,
                              "notes": list(draft.notes),
                              # What the plan was made from, so a saved plan
                              # shows the request as understood and what each
                              # file was found to hold.
                              "understanding": brief.as_record()},
            execution_stages=stages,
        )

        self._print_plan(plan)
        return plan

    def _print_plan(self, plan: ExecutionPlan):
        print("\n========================================")
        print("EXECUTION PLAN")
        print("========================================")
        for stage in plan.execution_stages:
            mode = "PARALLEL" if stage.parallel else "SEQUENTIAL"
            print(f"\nStage {stage.stage} [{mode}]")
            for tid in stage.tasks:
                desc = next((t.description for t in plan.tasks if t.task_id == tid), "")
                print(f" - {tid}: {desc}")
                
    def _save_graph(self, graph: nx.DiGraph):
        try:
            import matplotlib.pyplot as plt  # only when a picture is wanted
            plt.figure(figsize=(10, 6))
            pos = nx.spring_layout(graph)
            nx.draw(graph, pos, with_labels=True, node_color='lightblue', node_size=2000, 
                    font_size=10, font_weight='bold', arrows=True)
            plt.title("Dependency Graph")
            
            # Use the absolute OUTPUT_DIR
            graph_path = os.path.join(OUTPUT_DIR, "dependency_graph.png")
            plt.savefig(graph_path)
            plt.close()
            logger.info(f"Saved dependency graph to {graph_path}")
        except Exception as e:
            logger.error(f"Failed to save graph visualization: {e}")

async def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Brain Orchestrator")
    parser.add_argument("task", type=str, help="The complex user task to plan.")
    parser.add_argument("--output", type=str, default="execution_plan.json", help="Output JSON file name.")
    parser.add_argument("--file", action="append", default=[],
                        help="A file to plan with, as if uploaded. Repeatable.")
    args = parser.parse_args()

    brain = AgentBrain()
    plan = await brain.plan(args.task, uploads=[os.path.abspath(f) for f in args.file])
    
    # Save strictly inside the multi_agent_brain/outputs/ folder
    output_path = os.path.join(OUTPUT_DIR, args.output)
    plan.save(output_path)
    print(f"\nPlan saved to: {output_path}")

if __name__ == "__main__":
    asyncio.run(main())