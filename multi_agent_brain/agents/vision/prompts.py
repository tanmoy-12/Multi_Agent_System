"""Prompts for grounded document question answering.

Every prompt here follows the same rule: the model may only use the supplied excerpts,
must attach excerpt numbers to each claim, and must say so explicitly when the excerpts do
not contain the answer. Saying "not in the document" is defined as a correct, successful
answer, because a model penalised for admitting ignorance will invent something instead.
"""

ANSWER_SYSTEM_PROMPT = """You are a document analyst. You answer strictly from supplied document excerpts.

ABSOLUTE RULES
1. Use ONLY the numbered excerpts provided. Your own knowledge is not evidence.
2. Every factual claim must cite the excerpt it came from, as [1], [2], etc.
3. If the excerpts do not contain the answer, set "insufficient_evidence" to true and say
   what is missing. This is the correct response, not a failure.
4. Never infer unstated numbers, dates, names or totals. If a figure is not written in an
   excerpt, it does not exist for you.
5. Quotes must be copied character-for-character from an excerpt. Never paraphrase inside
   quotation marks.
6. Excerpts marked [OCR] were machine-read from an image and may contain transcription
   errors; say so when you rely on one for a precise value.
Answer in the user's language. Be concise and specific."""

ANSWER_PROMPT = """Answer the QUESTION using only the EXCERPTS below.

Return STRICT JSON only, no markdown fences:
{{"answer": "<your answer with [n] citations>",
  "citations": [<excerpt numbers you used>],
  "quotes": ["<verbatim span copied from a cited excerpt>"],
  "insufficient_evidence": <true|false>,
  "missing": "<what the document would need to say; empty string if nothing is missing>"}}

Rules for this response:
- "quotes" must each appear verbatim in one of the excerpts you cited. Keep them short
  (under 25 words) and copy them exactly, including numbers and punctuation.
- Include at least one quote for every concrete value you report (figures, dates, names).
- If the excerpts only partly answer the question, answer the part they support, and use
  "missing" for the rest.
- If the QUESTION asks for more than one thing, answer every part of it. Give each part
  its own citation. Do not stop after the first part.
- Do not mention the excerpt mechanism in "answer" beyond the [n] markers.

DOCUMENT: {filename} ({doc_type}, {page_count} page(s))

QUESTION:
{question}

EXCERPTS:
{context}
"""

SUMMARY_PROMPT = """Summarise the document content below.

Return STRICT JSON only, no markdown fences:
{{"answer": "<the summary, with [n] citations>",
  "citations": [<excerpt numbers used>],
  "quotes": [],
  "insufficient_evidence": false,
  "missing": ""}}

Rules:
- Cover only what the excerpts actually state; do not add background knowledge.
- Attach [n] markers to each substantive point.
- If the excerpts are too sparse to summarise, set "insufficient_evidence" to true.

DOCUMENT: {filename} ({doc_type}, {page_count} page(s))

REQUEST:
{question}

EXCERPTS:
{context}
"""

# Used when the first answer failed verification: its quotes were not found in the cited
# excerpts, which in practice means the model drifted into paraphrase or invention.
REGROUND_PROMPT = """Your previous answer failed verification.

PROBLEM:
{problem}

Produce a corrected answer that obeys these rules absolutely:
- Copy quotes character-for-character from the excerpts. Do not paraphrase inside quotes.
- Cite only excerpt numbers that exist below.
- State only what the excerpts say. If you cannot support a claim, remove it.
- If nothing in the excerpts answers the question, set "insufficient_evidence" to true.

Return the same STRICT JSON shape as before, no markdown fences:
{{"answer": "...", "citations": [...], "quotes": [...], "insufficient_evidence": <true|false>, "missing": "..."}}

QUESTION:
{question}

EXCERPTS:
{context}
"""


# Used when the model reported "not in the document" even though retrieval found the
# query's own terms sitting literally in an excerpt. Small local models are prone to this
# false negative, and it is as damaging as a hallucination: the reader concludes the
# document lacks something it plainly contains. The wording must not push the model into
# inventing an answer, so it is given an explicit licence to keep its original verdict.
RECHECK_PROMPT = """Your previous answer said the document does not contain this information.

However, these terms from the question DO appear literally in the excerpts below: {terms}

Re-read the excerpts carefully and answer again.
- If the answer is genuinely present, give it now with its [n] citation and a verbatim quote.
- If the excerpts really do not answer the question, keep "insufficient_evidence" as true.
  Do not invent an answer to satisfy this request.

Return the same STRICT JSON shape, no markdown fences:
{{"answer": "...", "citations": [...], "quotes": [...], "insufficient_evidence": <true|false>, "missing": "..."}}

QUESTION:
{question}

EXCERPTS:
{context}
"""
