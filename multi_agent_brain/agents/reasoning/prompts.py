"""Prompts for the advisory model.

The model is never asked what the answer is. By the time any of these prompts runs, the
answer already exists and has been recomputed. The prompts ask only for wording, for
caveats, and -- on high effort -- for objections that are then re-tested against the
engines. Every figure in the reply is checked back against the computed results, so a
model that invents one has its narration rejected rather than published.
"""

NARRATION_SYSTEM_PROMPT = (
    "You explain results that have already been computed and verified by exact "
    "symbolic engines. You never recompute, correct or second-guess them. You never "
    "state a number that does not appear in the computed results. You answer only "
    "from what you are given, and say plainly when something was not established."
)

NARRATION_PROMPT = """[MODE: EXPLAIN]
The question below was answered by deterministic engines (SymPy, NetworkX, NumPy). The
results were then independently recomputed and agreed. Your only job is to state the
answer in clear prose.

Return STRICT JSON only, no markdown fences:
{{"answer": "<the answer in 1-4 sentences>", "reasoning": "<why it follows, 1-3 sentences>", "caveats": ["<only real limitations>"]}}

HARD RULES
1. Every number you write must appear in COMPUTED RESULTS exactly as computed. Do not
   round, re-scale, re-derive or "tidy" any figure.
2. Do not add steps, methods or intermediate values that are not shown below.
3. If the results do not answer the question, say so in "answer" rather than filling
   the gap. An honest gap is correct; an invented bridge is not.
4. No flattery, no restating the question, no meta-commentary about these rules.
5. "caveats" holds real limitations only. Return [] when there are none.

QUESTION:
{question}

WHAT WAS COMPUTED (the only facts you may use):
{computed}

VERIFICATION:
{verification}
"""

REGROUND_PROMPT = """[MODE: EXPLAIN - CORRECTION]
Your previous answer stated figures that were never computed: {unsupported}

Those numbers do not exist in the computed results. Write the explanation again using
only the figures below, exactly as they appear. If a figure you wanted is not there,
omit the claim entirely rather than approximating it.

Return STRICT JSON only, same shape as before:
{{"answer": "...", "reasoning": "...", "caveats": [...]}}

QUESTION:
{question}

WHAT WAS COMPUTED (the only facts you may use):
{computed}
"""

CRITIQUE_PROMPT = """[MODE: CRITIQUE]
Below is a question, what was computed for it, and a draft answer. Find what is wrong
with the draft: a claim the results do not support, a question part left unanswered, an
assumption smuggled in, or a misreading of what was asked.

Return STRICT JSON only, no markdown fences:
{{"objections": [{{"claim": "<what the draft asserts>", "problem": "<why it is wrong or unsupported>", "recheck": "<an expression or premise set to re-test, or empty>"}}], "verdict": "sound" | "needs_revision"}}

HARD RULES
1. Do not invent arithmetic. If you suspect a figure, put it in "recheck" so the engine
   can settle it; do not assert your own value.
2. Only raise objections you can point at. Return an empty list and "sound" when the
   draft genuinely holds up -- inventing an objection to look thorough is a failure.
3. At most 3 objections, most serious first.

QUESTION:
{question}

WHAT WAS COMPUTED:
{computed}

DRAFT ANSWER:
{draft}
"""

PLANNING_PROMPT = """[MODE: PLAN]
A question is below, with the deterministic capabilities available. Suggest which
capabilities would answer it. Your suggestion is advisory: a planner validates it and
discards anything unsupported.

Return STRICT JSON only, no markdown fences:
{{"steps": [{{"capability": "<one of the listed ids>", "why": "<one clause>"}}], "unanswerable": false}}

HARD RULES
1. Use only capability ids from the list. Do not invent one.
2. Return "unanswerable": true with empty steps when no listed capability fits. That is
   a useful answer, not a failure.
3. At most {max_steps} steps.

AVAILABLE CAPABILITIES:
{capabilities}

QUESTION:
{question}
"""
