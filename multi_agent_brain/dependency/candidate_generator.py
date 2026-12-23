"""Which pairs of tasks are worth asking the reasoner about.

This stage used to rank pairs by embedding cosine similarity alone, above a
threshold. That is the wrong signal, and it failed in the obvious way. The goal
"write an LRU cache, document it, save it as a PDF" decomposed into three tasks
and produced **one** candidate pair: T1 and T2 are textually alike ("LRU cache"
in both) so they scored above the line, while T3 ("Save the documentation in PDF
format") shares almost no vocabulary with either. T3 was handed no dependency, ran
in the first stage alongside the task whose output it existed to save, found
nothing, and reported success.

Similarity is not dependency, in either direction:

* "Summarise chapter 1" and "summarise chapter 2" are nearly identical and
  completely independent.
* "Scrape the prices" and "render the chart" share no words and are strictly
  ordered.

So similarity is kept, as one weak signal among several, and the signals that
actually indicate a dependency are added beside it:

**Production and consumption.** The strongest signal there is. A task that names
in its description or inputs the thing another task's ``expected_output``
produces is reading that task's output.

**Anaphora.** "Save **it** as a PDF", "chart **these results**", "review **the
above**". A task referring to something it never names is referring to the task
before it. This is exactly the signal the LRU plan needed and cosine similarity
cannot see, because a pronoun carries no topic.

**Sequence markers.** "then", "after that", "finally", "once ... is done".

**Adjacency.** The decomposer emits tasks in the order it intends them to happen.
That order is a prior, not a fact -- so an adjacent pair is always put to the
reasoner, which is free to answer "independent". The cost of asking is one model
call; the cost of not asking is the failure above.

Nothing here decides a dependency. This stage decides what gets *asked*, and
errs toward asking: a pair never put to the reasoner can never become an edge.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from ..config import settings
from ..models.task import Task

logger = logging.getLogger(__name__)

#: Words that carry no topic. Dropped before comparing two tasks' vocabulary, or
#: "the" and "of" would make every pair look related.
_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "get",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "out",
    "that", "the", "their", "then", "there", "these", "they", "this", "those",
    "to", "up", "use", "using", "was", "were", "which", "with", "within",
    "task", "tasks", "step", "steps", "please", "should", "must", "will",
    "provide", "given", "make", "create", "generate", "produce", "write",
    "based", "about", "also", "each", "all", "any", "both", "new", "one",
}

#: A reference to something the task never names. The clearest evidence that it
#: continues work started elsewhere.
_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|them|they|this|that|these|those|the\s+above|the\s+result\w*|"
    r"the\s+output\w*|the\s+previous|the\s+preceding|the\s+earlier|"
    r"the\s+generated|the\s+produced|the\s+resulting|the\s+former|"
    r"the\s+same|such)\b",
    re.IGNORECASE)

#: Explicit ordering in the task's own wording.
_SEQUENCE_RE = re.compile(
    r"\b(?:then|afterwards?|after\s+that|subsequently|next|finally|lastly|"
    r"once\s+\w+\s+is|following\s+the|based\s+on\s+the|from\s+the\s+result\w*|"
    r"using\s+the\s+(?:result\w*|output\w*|generated|produced))\b",
    re.IGNORECASE)

# ---- how much each signal is worth -----------------------------------------
# Scores are a ranking device, not probabilities. They decide the order in which
# pairs are put to the reasoner when the budget cannot cover them all.
W_SIMILARITY = 1.0        # related subject matter: weak, and symmetric
W_OUTPUT_FLOW = 3.0       # one task names what another produces
W_ANAPHORA = 2.0          # refers to something it does not name
W_SEQUENCE = 1.5          # says outright that it comes after something
W_ADJACENT = 1.0          # the decomposer's own ordering

#: An adjacent pair is always asked about, whatever it scores.
ALWAYS_ASK_ADJACENT = True

#: Below this many tasks every pair is asked about: the reasoner call budget is
#: n*(n-1)/2, which at six tasks is fifteen calls and at three is three.
ASK_EVERY_PAIR_BELOW = 6


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9_]{2,}", (text or "").lower())
            if w not in _STOPWORDS}


def _task_text(task: Task) -> str:
    return " ".join(filter(None, [
        task.description, task.objective, " ".join(task.inputs or []),
        task.expected_output]))


def _consumes(consumer: Task, producer: Task) -> float:
    """How strongly ``consumer`` reads what ``producer`` makes, 0.0 to 1.0.

    Measured against the producer's ``expected_output`` only. Comparing whole
    descriptions would score two tasks on the same subject as a data flow, which
    is the mistake this module exists to stop making.
    """
    produced = _words(producer.expected_output)
    if not produced:
        return 0.0
    wanted = _words(" ".join(consumer.inputs or [])) | _words(consumer.description)
    if not wanted:
        return 0.0
    overlap = produced & wanted
    return len(overlap) / len(produced)


class CandidateGenerator:
    def __init__(self, embedding_provider):
        self.embedding_provider = embedding_provider
        self.threshold = settings.SIMILARITY_THRESHOLD
        self.max_candidates_total = settings.MAX_CANDIDATES_PER_TASK * 10

    def generate_embeddings(self, tasks: Sequence[Task]) -> Dict[str, List[float]]:
        embeddings = {}
        for task in tasks:
            embeddings[task.task_id] = self.embedding_provider.embed(_task_text(task))
        return embeddings

    # ---- scoring -----------------------------------------------------------

    @staticmethod
    def _cosine(vec_a, vec_b) -> float:
        a, b = np.asarray(vec_a, dtype=float), np.asarray(vec_b, dtype=float)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            return 0.0
        return float(np.dot(a, b) / norm)

    def _score_pair(self, earlier: Task, later: Task, similarity: float,
                    adjacent: bool) -> Tuple[float, List[str]]:
        """A ranking score for one ordered pair, and the reasons behind it."""
        score, reasons = 0.0, []

        if similarity >= self.threshold:
            score += W_SIMILARITY * similarity
            reasons.append(f"similar ({similarity:.2f})")

        # Checked both ways round: the decomposer's order is a prior, not a fact,
        # and a plan that lists the consumer first is still a data flow.
        forward = _consumes(later, earlier)
        backward = _consumes(earlier, later)
        flow = max(forward, backward)
        if flow >= 0.25:
            score += W_OUTPUT_FLOW * flow
            reasons.append(f"output flow ({flow:.2f})")

        if _ANAPHORA_RE.search(later.description or ""):
            score += W_ANAPHORA
            reasons.append("refers to something it does not name")

        if _SEQUENCE_RE.search(later.description or ""):
            score += W_SEQUENCE
            reasons.append("states its own ordering")

        if adjacent:
            score += W_ADJACENT
            reasons.append("adjacent in the decomposition")

        return score, reasons

    # ---- selection ---------------------------------------------------------

    def generate_candidates(self, tasks: Sequence[Task],
                            embeddings: Dict[str, List[float]]
                            ) -> List[Tuple[str, str, float]]:
        """Ordered pairs to put to the reasoner, most promising first.

        The returned third value stays the cosine similarity, because that is
        what the reasoner is given as context and what every caller expects. The
        composite score decides *selection*, not what the reasoner is told.
        """
        ids = [t.task_id for t in tasks]
        if len(ids) < 2:
            logger.info("Generated 0 candidate dependency pairs (fewer than two tasks).")
            return []

        by_id = {t.task_id: t for t in tasks}
        position = {task_id: index for index, task_id in enumerate(ids)}
        ask_everything = len(ids) < ASK_EVERY_PAIR_BELOW

        scored: List[Tuple[float, str, str, float, bool, List[str]]] = []
        for i, id_a in enumerate(ids):
            for id_b in ids[i + 1:]:
                similarity = self._cosine(embeddings.get(id_a, []),
                                          embeddings.get(id_b, []))
                adjacent = abs(position[id_b] - position[id_a]) == 1
                score, reasons = self._score_pair(by_id[id_a], by_id[id_b],
                                                  similarity, adjacent)
                forced = (ALWAYS_ASK_ADJACENT and adjacent) or ask_everything
                if score > 0 or forced:
                    scored.append((score, id_a, id_b, similarity, forced, reasons))

        # Forced pairs first so a budget cut never drops one, then by score.
        scored.sort(key=lambda row: (row[4], row[0]), reverse=True)
        budget = max(self.max_candidates_total, len(ids) - 1)
        kept = scored[:budget]
        dropped = len(scored) - len(kept)

        for score, id_a, id_b, similarity, forced, reasons in kept:
            logger.debug("[CANDIDATE] %s~%s score=%.2f sim=%.2f %s%s",
                         id_a, id_b, score, similarity,
                         "; ".join(reasons) or "no signal",
                         " [always asked]" if forced else "")

        logger.info(
            "Generated %d candidate dependency pairs from %d tasks "
            "(%d possible, %d dropped by budget).",
            len(kept), len(ids), len(ids) * (len(ids) - 1) // 2, dropped)
        return [(id_a, id_b, similarity) for _, id_a, id_b, similarity, _, _ in kept]
