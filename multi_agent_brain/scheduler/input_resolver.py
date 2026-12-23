# multi_agent_brain/scheduler/input_resolver.py
from typing import Any, Dict

from ..models.execution_plan import TaskExecutionDetail
from .output_manager import OutputManager


class InputResolver:
    """Turns a task's dependencies into its resolved inputs.

    Three views are published side by side:

    ``inputs[<key>]`` from the task's own ``input_schema``
        Static inputs the plan states directly: which file to read, which question to
        answer, how much effort to spend. Without these a plan can say nothing to an
        agent except in prose, and every agent has to re-derive its own parameters by
        parsing the task description -- so a plan naming
        ``{"datasets": ["orders.csv"]}`` was ignored and the analysis agent failed for
        want of a dataset it had been given. Only a mapping is used; ``input_schema``
        is also allowed to be a free-text string, which describes a shape rather than
        supplying values and is passed through under ``input_schema_text`` instead.

    ``inputs[<dep_id>]``
        The dependency's raw ``output``. Unchanged, so existing agents keep working.

    ``inputs["upstream"][<dep_id>]``
        A structured record of the same dependency: its output plus the producing
        agent's ``output_contract``, artifacts and workspace. A bare ``output`` string
        loses everything an agent needs to build on a predecessor's work (which files
        were produced, where they live, what API they expose), so agents that know how
        to consume the richer form can read it here. Agents that do not are unaffected.
        A dependency that never ran appears here too, with ``status: "blocked"``,
        so a reporting task can say what did not happen.

    Dependency outputs are applied last and win on a key clash: a value another task
    just computed is more current than one written into the plan beforehand.
    """

    def __init__(self, output_manager: OutputManager):
        self.output_manager = output_manager

    def resolve(self, task: TaskExecutionDetail) -> Dict[str, Any]:
        inputs: Dict[str, Any] = {}
        upstream: Dict[str, Any] = {}

        schema = task.input_schema
        if isinstance(schema, dict):
            # Reserved keys are the resolver's own; a plan must not be able to forge
            # an upstream record or claim a dependency it does not have.
            reserved = {"upstream"} | set(task.dependencies)
            inputs.update({key: value for key, value in schema.items()
                           if key not in reserved})
        elif isinstance(schema, str) and schema.strip():
            inputs["input_schema_text"] = schema.strip()

        for dep_id in task.dependencies:
            dep_result = self.output_manager.get_result(dep_id)
            if not dep_result:
                # The dependency produced no result at all, which means it never ran:
                # something it needed failed and the scheduler blocked it. Skipping it
                # here used to make it invisible downstream, so a reporting task that
                # runs anyway (``always_run``) could not report the one thing a reader
                # most needs to know -- that part of the plan did not happen.
                upstream[dep_id] = {
                    "task_id": dep_id,
                    "status": "blocked",
                    "agent_id": "",
                    "output": None,
                    "artifacts": [],
                    "workspace": None,
                    "output_contract": None,
                    "error": None,
                }
                continue

            if dep_result.output:
                inputs[dep_id] = dep_result.output

            metadata = dep_result.metadata or {}
            upstream[dep_id] = {
                "task_id": dep_id,
                "status": dep_result.status,
                "agent_id": dep_result.agent_id,
                "output": dep_result.output,
                "artifacts": list(dep_result.artifacts or []),
                "workspace": metadata.get("workspace"),
                "output_contract": metadata.get("output_contract"),
                # Why it failed, which is the one thing a dependent task -- and any
                # report on the run -- most needs when it did. Without it a report
                # could only say that something failed, not what went wrong.
                "error": dep_result.error,
            }

        if upstream:
            inputs["upstream"] = upstream
        return inputs
