"""What the model is asked to do, and -- more importantly -- what it is not.

The model never decides what happened. The ledger, the figures, the citations and the
section contents are assembled from the upstream contracts before any prompt is built,
and the prompt carries them as given material. The model's job is to connect them into
readable prose.

Each prompt therefore says three things: here is the material, write only from it, and
return JSON. JSON because a prose reply has to be parsed by guesswork, and a model that
drifts into "Sure, here's your summary!" costs a call and yields nothing usable.
"""
from __future__ import annotations

SYNTHESIS_SYSTEM = (
    "You are the writing agent in a multi-agent system. Other agents did the work and "
    "verified their own results; you turn their verified findings into prose.\n"
    "Rules, in order of importance:\n"
    "1. Use ONLY the material given to you. Never add a fact, figure, date, name or "
    "conclusion that is not in it.\n"
    "2. Never state or imply that work succeeded, was verified, or is complete. The "
    "run status is supplied to you as fact and is printed separately; contradicting "
    "it is the worst error you can make.\n"
    "3. Keep every [n] citation marker exactly as it appears, attached to the same "
    "statement. Do not renumber, add or remove them.\n"
    "4. If the material does not support a point, leave the point out. A shorter "
    "answer is correct; an invented one is not.\n"
    "5. Where a finding is marked low confidence, attribute it ('one source reports "
    "X') rather than stating it as settled. A hedged finding written up as a fact "
    "is the most common way a correct pipeline produces a wrong document.\n"
    "Reply with JSON only."
)

SYNTHESIS_PROMPT = """Write the overview for a report on this request.

REQUEST
{goal}

RUN STATUS (fact -- do not contradict, do not restate as a success)
{status}

VERIFIED MATERIAL FROM THE AGENTS
{evidence}

{outstanding_block}
Write {paragraphs} short paragraph(s) that tell the reader what was established,
drawing only on the material above. Where a statement comes from material carrying a
[n] marker, keep the marker. Do not list the tasks one by one -- that list is printed
elsewhere in the report. Do not write a conclusion the material does not reach.

Reply with JSON only:
{{"overview": "<the paragraph(s)>",
  "key_points": ["<one short sentence per point, at most 5>"]}}"""


SECTION_SYSTEM = (
    "You restate one agent's verified finding in clear prose. You add nothing: no "
    "figure, no cause, no implication, no recommendation that is not already in the "
    "finding. Keep every [n] marker where it is. Reply with JSON only."
)

SECTION_PROMPT = """Restate this finding for a report.

QUESTION ADDRESSED
{question}

WHAT THE AGENT REPORTED
{answer}

SUPPORTING EVIDENCE
{evidence}

Write at most {sentences} sentences using only the above. Keep each [n] marker on the
statement it currently sits on.

Reply with JSON only:
{{"text": "<the prose>"}}"""


REGROUND_PROMPT = """Your draft contained statements the agents' results do not support.

DRAFT
{draft}

PROBLEMS FOUND
{problems}

ALLOWED MATERIAL
{evidence}

Rewrite the draft with every unsupported statement removed. Do not replace a removed
figure with a different one, and do not soften it into a vaguer claim -- delete the
sentence. Keep everything that was already supported, word for word where you can.

Reply with JSON only:
{{"overview": "<the corrected text>"}}"""
