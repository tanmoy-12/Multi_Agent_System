

# ---------------------------------------------------------------------------
# A task's own static inputs
#
# Before this, InputResolver resolved dependencies and nothing else, so a plan
# could say nothing to a task except in prose. A plan naming
# {"datasets": ["orders.csv"]} was discarded and the analysis agent then failed
# for want of a dataset the plan had given it.
# ---------------------------------------------------------------------------

class TestStaticInputs:
    def _resolver(self):
        from multi_agent_brain.scheduler.input_resolver import InputResolver
        from multi_agent_brain.scheduler.output_manager import OutputManager
        return InputResolver(OutputManager("plan"))

    def _task(self, **kwargs):
        from multi_agent_brain.models.execution_plan import TaskExecutionDetail
        base = dict(task_id="T1", description="a task")
        base.update(kwargs)
        return TaskExecutionDetail(**base)

    def test_a_mapping_reaches_the_agent(self):
        resolved = self._resolver().resolve(self._task(
            input_schema={"datasets": ["orders.csv"], "question": "the mean?"}))
        assert resolved["datasets"] == ["orders.csv"]
        assert resolved["question"] == "the mean?"

    def test_free_text_is_passed_through_separately(self):
        # A string input_schema describes a shape rather than supplying values, so
        # it must not be mistaken for inputs.
        resolved = self._resolver().resolve(
            self._task(input_schema="a JSON object with a summary field"))
        assert resolved == {"input_schema_text": "a JSON object with a summary field"}

    def test_no_schema_resolves_to_nothing(self):
        assert self._resolver().resolve(self._task()) == {}

    def test_a_plan_cannot_forge_an_upstream_record(self):
        resolved = self._resolver().resolve(self._task(
            dependencies=["A"], input_schema={"upstream": "forged", "A": "forged",
                                              "real": 1}))
        assert resolved["real"] == 1
        # Neither reserved key survives from the plan. "A" produced no result, so
        # the resolver records it as blocked -- which is its own record, not the
        # plan's forged one.
        assert resolved["upstream"] == {
            "A": {"task_id": "A", "status": "blocked", "agent_id": "", "output": None,
                  "artifacts": [], "workspace": None, "output_contract": None,
                  "error": None}}
        assert "A" not in {k: v for k, v in resolved.items() if k != "upstream"}

    def test_a_dependency_output_wins_over_a_static_value(self):
        from multi_agent_brain.models.execution_plan import TaskResult
        from multi_agent_brain.scheduler.input_resolver import InputResolver
        from multi_agent_brain.scheduler.output_manager import OutputManager
        store = OutputManager("plan")
        store.store_result(TaskResult(task_id="A", status="success",
                                      output="computed just now"))
        resolved = InputResolver(store).resolve(self._task(
            task_id="B", dependencies=["A"], input_schema={"note": "static"}))
        assert resolved["A"] == "computed just now"
        assert resolved["note"] == "static"


# ------------------------------------------------- candidate selection

class _BagOfWords:
    """A deterministic stand-in for the embedding provider."""

    def embed(self, text):
        import hashlib
        vector = [0.0] * 64
        for word in str(text).lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        return vector


def _pairs(tasks):
    from multi_agent_brain.dependency.candidate_generator import CandidateGenerator
    generator = CandidateGenerator(_BagOfWords())
    embeddings = generator.generate_embeddings(tasks)
    return {frozenset((a, b))
            for a, b, _ in generator.generate_candidates(tasks, embeddings)}


class TestCandidateGeneration:
    """Similarity is not dependency, in either direction.

    The live failure: "write an LRU cache, document it, save it as a PDF"
    produced exactly one candidate pair. T1 and T2 share the words "LRU cache"
    and scored above the cosine threshold; T3 ("Save the documentation in PDF
    format") shares almost nothing with either, so it was handed no dependency,
    ran in the first stage alongside the task whose output it existed to save,
    found nothing, and reported success.
    """

    def test_the_lru_plan_asks_about_every_pair(self):
        from multi_agent_brain.models.task import Task
        tasks = [
            Task(task_id="T1",
                 description="Generate Python code for an LRU cache implementation",
                 expected_output="Python source code for an LRU cache"),
            Task(task_id="T2",
                 description="Generate documentation for the LRU cache implementation",
                 expected_output="Markdown documentation describing the LRU cache"),
            Task(task_id="T3",
                 description="Save the documentation in PDF format",
                 expected_output="A PDF file of the documentation"),
        ]
        pairs = _pairs(tasks)
        assert frozenset(("T2", "T3")) in pairs, \
            "the pair cosine similarity missed is the one that mattered"
        assert frozenset(("T1", "T2")) in pairs

    def test_a_task_referring_to_something_it_does_not_name_is_asked_about(self):
        """"Render a chart of it" shares no vocabulary with anything."""
        from multi_agent_brain.models.task import Task
        tasks = [
            Task(task_id="A", description="Compute the year on year inflation change",
                 expected_output="A percentage figure"),
            Task(task_id="B", description="Render a chart of it",
                 expected_output="A PNG image"),
        ]
        assert frozenset(("A", "B")) in _pairs(tasks)

    def test_adjacent_pairs_are_always_asked_about(self):
        """The decomposer's ordering is a prior worth one model call."""
        from multi_agent_brain.models.task import Task
        tasks = [Task(task_id=f"T{i}", description=d, expected_output=d)
                 for i, d in enumerate(
                     ["alpha beta", "gamma delta", "epsilon zeta",
                      "eta theta", "iota kappa", "lambda mu"], start=1)]
        pairs = _pairs(tasks)
        for i in range(1, len(tasks)):
            assert frozenset((f"T{i}", f"T{i+1}")) in pairs

    def test_output_flow_is_measured_against_the_producers_output_only(self):
        """Two tasks on the same subject are not a data flow."""
        from multi_agent_brain.dependency.candidate_generator import _consumes
        from multi_agent_brain.models.task import Task

        producer = Task(task_id="A",
                        description="Extract the text of the ONS bulletin",
                        expected_output="Extracted bulletin text")
        consumer = Task(task_id="B",
                        description="Compute the change from the extracted "
                                    "bulletin text",
                        expected_output="A percentage")
        unrelated = Task(task_id="C", description="Book a meeting room",
                         expected_output="A room booking")

        assert _consumes(consumer, producer) > 0.3
        assert _consumes(unrelated, producer) == 0.0

    def test_a_single_task_produces_no_pairs(self):
        from multi_agent_brain.models.task import Task
        assert _pairs([Task(task_id="T1", description="do it")]) == set()

    def test_the_budget_never_drops_an_adjacent_pair(self):
        from multi_agent_brain.dependency.candidate_generator import CandidateGenerator
        from multi_agent_brain.models.task import Task

        tasks = [Task(task_id=f"T{i}", description=f"step {i} of the work",
                      expected_output=f"result {i}") for i in range(1, 13)]
        generator = CandidateGenerator(_BagOfWords())
        generator.max_candidates_total = 5          # far below what 12 tasks want
        embeddings = generator.generate_embeddings(tasks)
        pairs = {frozenset((a, b))
                 for a, b, _ in generator.generate_candidates(tasks, embeddings)}
        for i in range(1, 12):
            assert frozenset((f"T{i}", f"T{i+1}")) in pairs
