from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Literal

class DependencyDecision(BaseModel):
    """Which of two tasks must finish first.

    This was a relational label: ``A_DEPENDS_ON_B`` | ``B_DEPENDS_ON_A`` |
    ``INDEPENDENT``. A small local model mixes those two up. On a real run it
    answered ``A_DEPENDS_ON_B`` while its own ``reason`` read "Task B (T3) requires
    the output of Task A (T2)" -- the exact opposite of the label it chose. The
    planner believed the label, so "write the documentation for the LRU cache" was
    scheduled before "write the LRU cache", and the code task was marked blocked
    behind the documentation task that was supposed to describe it.

    Naming the task that runs first removes the indirection. There is no A and B to
    transpose any more, just an id that either matches one of the two tasks or does
    not, and an id that matches neither is discarded rather than guessed at.
    """

    #: The ``task_id`` that must finish first, or "NONE" when the two are
    #: independent. Compared case-insensitively against the pair's real ids.
    first: str
    confidence: float = 0.5
    reason: str = ""
    required_output: Optional[str] = None

class DependencyEdge(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    
    from_task: str = Field(alias="from", serialization_alias="from")
    to_task: str = Field(alias="to", serialization_alias="to")
    reason: str
    confidence: float
    score: float = 0.0

class DependencyScore(BaseModel):
    semantic_similarity: float = 0.0
    input_output_match: float = 0.0
    llm_confidence: float = 0.0
    total_score: float = 0.0