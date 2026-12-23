DECOMPOSE_PROMPT = """You are an expert task decomposer for a multi-agent AI system.
Break down the user task into atomic, executable, and independent tasks.

RULES:
1. Every task must represent one meaningful executable operation.
2. Avoid unnecessarily tiny tasks or combining independent operations.
3. A task should have clear inputs and expected outputs.
4. Do not create dependencies during decomposition unless absolutely obvious.
5. required_capabilities MUST be chosen ONLY from this controlled vocabulary.
   Give each one as its own string. Never put an agent name such as
   "writing_agent" in required_capabilities, and never join several words into
   one string:
   {capability_vocab}
6. required_tools MUST be chosen ONLY from this list (use [] if none):
   {tools_vocab}
   Pick file_writer/file_reader/python_executor whenever code must be written or run.
7. If the task asks for a program or script, include "python" and "code_generation"
   in required_capabilities.
8. If a task's output is a FILE for the user to open -- a PDF, Word document,
   Excel spreadsheet, Markdown or text file -- say so in its description
   ("...and save it as a PDF"), put "document_generation" in
   required_capabilities and "document_export" in required_tools. There should
   be exactly one such task, and it comes last: the other tasks gather and work
   out the content, and this one turns their results into the file.
9. A task that works on what an earlier task produced is NOT a repeat of that
   task. "Compare the technologies found" and "identify the gaps" consume
   research; they do not each go and search the web again. Give such a task the
   capability for the thinking it does, not for the work that produced its
   input.

Return STRICT JSON matching this schema:
{{
  "tasks": [
    {{
      "task_id": "T1",
      "description": "Brief description",
      "objective": "Goal of task",
      "inputs": ["List of inputs"],
      "expected_output": "Output produced",
      "required_capabilities": ["chosen from controlled vocabulary"],
      "required_tools": ["chosen from tools list"],
      "priority": "high|medium|low",
      "input_schema": "String description OR JSON object of input data structure",
      "output_schema": "String description OR JSON object of output data structure"
    }}
  ]
}}

User Task: {user_task}
"""

DEPENDENCY_REASONING_PROMPT = """You decide the execution order of two tasks in a workflow.

TASK {task_a_id}
  Does: {task_a_desc}
  Needs as input: {task_a_in}
  Produces: {task_a_out}

TASK {task_b_id}
  Does: {task_b_desc}
  Needs as input: {task_b_in}
  Produces: {task_b_out}

Question: does either task need the OTHER task's output before it can start?

- If {task_b_id} consumes what {task_a_id} produces, then {task_a_id} runs first.
- If {task_a_id} consumes what {task_b_id} produces, then {task_b_id} runs first.
- If neither consumes the other's output, they are independent. Two tasks that merely
  talk about the same subject are independent; only a real flow of data counts.

Answer with the ID of the task that must FINISH FIRST, or "NONE" if independent.
Write the id exactly as given above.

Return STRICT JSON and nothing else:
{{
  "first": "{task_a_id}" or "{task_b_id}" or "NONE",
  "confidence": 0.0 to 1.0,
  "reason": "One sentence naming what flows from the first task to the second.",
  "required_output": "The specific output that flows, or empty if independent"
}}
"""

CYCLE_REPAIR_PROMPT = """A cycle was detected in a task dependency graph.
Cycle tasks:
{cycle_tasks}

Current edges in cycle:
{cycle_edges}

Determine which edge is logically incorrect and should be removed or reversed to break the cycle.
Return STRICT JSON:
{{
  "edge_to_remove": {{"from": "T?", "to": "T?"}} or null,
  "edge_to_reverse": {{"from": "T?", "to": "T?"}} or null,
  "reason": "Explanation"
}}
"""