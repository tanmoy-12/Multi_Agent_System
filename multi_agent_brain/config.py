import os
from pathlib import Path

from dotenv import load_dotenv

# Load the project's .env explicitly rather than letting python-dotenv search.
# find_dotenv() walks up from the *calling* frame's file, which does not exist when
# the interpreter is driven from stdin or with -c; the search then silently finds
# nothing and every API key reads as unset. An absolute path cannot fail that way.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()  # also honour a .env beside the working directory, if there is one

#: The one general-purpose model every text agent uses unless told otherwise.
#:
#: Measured on this project's own planning benchmark (14 real requests, CPU
#: only): qwen2.5:3b chose the right agents for 11/14 with no repairs and
#: 14/14 with the plan doctor, at ~11 s a plan; llama3.2 managed 5/14, and
#: qwen2.5-coder:7b 11/14 at more than twice the time. qwen2.5:3b also keeps
#: a third of llama3.2's KV cache at the same context (2 KV heads against 8),
#: which matters on a 16 GB machine where the models do not all fit at once.
#: Using one model for every text agent means two models in rotation per run
#: (this one and the coder) instead of three, and so fewer evictions.
TEXT_MODEL_DEFAULT = os.getenv("TEXT_MODEL", "qwen2.5:3b")


class Settings:
    TEXT_MODEL: str = TEXT_MODEL_DEFAULT
    LLM_MODEL: str = os.getenv("LLM_MODEL", TEXT_MODEL_DEFAULT)
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))
    MAX_CANDIDATES_PER_TASK: int = int(os.getenv("MAX_CANDIDATES_PER_TASK", "5"))
    DEPENDENCY_WEIGHTS: dict = {
        "semantic": 0.25,
        "io": 0.25,
        "llm": 0.50
    }

    # ---- Coding Agent settings ----
    CODING_LLM_MODEL: str = os.getenv("CODING_LLM_MODEL", "qwen2.5-coder:7b")
    CODING_LLM_TEMPERATURE: float = float(os.getenv("CODING_LLM_TEMPERATURE", "0.2"))
    # Measured on this CPU-only machine: qwen2.5-coder:7b writes a program in
    # ~65 s warm; a cold load under memory pressure took 141 s on its own. The
    # old 180 s could time out a call that was working. 300 s covers a cold
    # load plus generation; a call still going past that is stalled on memory,
    # and CODING_FALLBACK_MODEL takes over instead of retrying the same model.
    CODING_LLM_TIMEOUT: float = float(os.getenv("CODING_LLM_TIMEOUT", "300.0"))
    # A lighter coder that takes over when the primary stalls past the timeout
    # above (on this machine, a sign of memory pressure, not of a hard task).
    # Measured idle: qwen2.5-coder:7b ~65 s per program and follows the
    # "explain with docstrings" instruction; qwen2.5-coder:3b ~27 s, also
    # runs clean, but follows instructions less closely. Empty disables it.
    CODING_FALLBACK_MODEL: str = os.getenv("CODING_FALLBACK_MODEL",
                                           "qwen2.5-coder:3b")
    CODING_WORKSPACE_DIR: str = os.getenv("CODING_WORKSPACE_DIR", os.path.join("outputs", "coding_workspace"))
    SANDBOX_BACKEND: str = os.getenv("SANDBOX_BACKEND", "auto")  # auto | docker | restricted_host
    SANDBOX_DOCKER_IMAGE: str = os.getenv("SANDBOX_DOCKER_IMAGE", "python:3.11-slim")
    SANDBOX_TIMEOUT: float = float(os.getenv("SANDBOX_TIMEOUT", "30.0"))
    SANDBOX_MAX_OUTPUT_CHARS: int = int(os.getenv("SANDBOX_MAX_OUTPUT_CHARS", "8000"))

    # What the coding agent does after it has written the code.
    #   deliver - write it, run it once as a smoke check, hand it over. The code
    #             is the deliverable and is returned whatever the run did. At
    #             most one repair, and only for a fault in the code itself: a
    #             missing library is reported, not repaired, because no edit to
    #             the file installs it. Tests are not generated. This is how a
    #             coding assistant behaves -- give the code, let the person come
    #             back if it is wrong.
    #   strict  - the old gate: the program must run clean and pass generated
    #             tests or the task fails and the code is discarded.
    CODING_DELIVERY: str = os.getenv("CODING_DELIVERY", "deliver").strip().lower()

    # Repair budgets. The deliver mode caps repairs at CODING_DELIVER_REPAIRS
    # regardless; CODING_MAX_REPAIRS applies in strict mode.
    CODING_MAX_REPAIRS: int = int(os.getenv("CODING_MAX_REPAIRS", "2"))
    CODING_MAX_TEST_REPAIRS: int = int(os.getenv("CODING_MAX_TEST_REPAIRS", "2"))
    # One, by the user's instruction: deliver the code, don't loop on fixes.
    CODING_DELIVER_REPAIRS: int = int(os.getenv("CODING_DELIVER_REPAIRS", "1"))
    # Generate and run tests in deliver mode. Off: in a live run the test pass
    # was half the elapsed time and its most common verdict was a broken test
    # harness, not a broken program.
    CODING_DELIVER_TESTS: bool = os.getenv("CODING_DELIVER_TESTS", "false").strip().lower() in ("1", "true", "yes")

    # How much authority LLM-written tests have over the task verdict.
    #   strict  - any failing generated test fails the task
    #   lenient - only a genuine AssertionError fails the task; a broken test harness
    #             (ImportError/SyntaxError/NameError in the test itself) is reported as a
    #             warning because the program under test already ran clean
    #   off     - tests are generated and reported but never fail the task
    CODING_TEST_GATE: str = os.getenv("CODING_TEST_GATE", "lenient").strip().lower()

    # ---- Vision / Document Agent settings ----
    # Text model: reads extracted document text and answers questions over it.
    # llama3.2 is the default over qwen2.5:3b on measured behaviour: asked "how many
    # permission tests passed" against a page stating "Permissions 8 tests", qwen2.5:3b
    # answered "4" with an empty quote, while llama3.2 answered "8" and quoted the row
    # verbatim. Instruction-following on the quote-and-cite contract is what this agent
    # depends on, so it matters more here than raw model size.
    VISION_TEXT_MODEL: str = os.getenv("VISION_TEXT_MODEL", TEXT_MODEL_DEFAULT)
    # Vision model: used only for pixels (image files, scanned pages with no text layer).
    VISION_IMAGE_MODEL: str = os.getenv("VISION_IMAGE_MODEL", "moondream")
    VISION_LLM_TIMEOUT: float = float(os.getenv("VISION_LLM_TIMEOUT", "300.0"))
    VISION_LLM_TEMPERATURE: float = float(os.getenv("VISION_LLM_TEMPERATURE", "0.0"))
    VISION_CONTEXT_WINDOW: int = int(os.getenv("VISION_CONTEXT_WINDOW", "8192"))
    VISION_ANSWER_MAX_TOKENS: int = int(os.getenv("VISION_ANSWER_MAX_TOKENS", "1200"))
    VISION_OCR_MAX_TOKENS: int = int(os.getenv("VISION_OCR_MAX_TOKENS", "512"))

    # Extraction limits.
    VISION_MAX_FILE_MB: int = int(os.getenv("VISION_MAX_FILE_MB", "50"))
    VISION_MAX_PAGES: int = int(os.getenv("VISION_MAX_PAGES", "300"))
    # OCR is far slower than text extraction, so scanned pages are capped separately.
    VISION_MAX_OCR_PAGES: int = int(os.getenv("VISION_MAX_OCR_PAGES", "20"))
    VISION_IMAGE_MAX_DIMENSION: int = int(os.getenv("VISION_IMAGE_MAX_DIMENSION", "1400"))
    VISION_PDF_RENDER_DPI: int = int(os.getenv("VISION_PDF_RENDER_DPI", "160"))

    # Chunking and retrieval.
    VISION_CHUNK_TOKENS: int = int(os.getenv("VISION_CHUNK_TOKENS", "320"))
    VISION_CHUNK_OVERLAP: int = int(os.getenv("VISION_CHUNK_OVERLAP", "60"))
    VISION_TOP_K: int = int(os.getenv("VISION_TOP_K", "8"))

    # Grounding strictness for answers over documents:
    #   strict - unverifiable claims are stripped and the answer is marked ungrounded
    #   warn   - the answer is returned with a grounding warning attached
    #   off    - no verification (not recommended)
    VISION_GROUNDING: str = os.getenv("VISION_GROUNDING", "strict").strip().lower()

    # ---- Data Analysis Agent settings ----
    # Narration only. Every figure is computed with pandas/numpy and verified against
    # those computations, so the model never decides a number.
    ANALYSIS_TEXT_MODEL: str = os.getenv("ANALYSIS_TEXT_MODEL", TEXT_MODEL_DEFAULT)
    ANALYSIS_LLM_TIMEOUT: float = float(os.getenv("ANALYSIS_LLM_TIMEOUT", "300.0"))
    ANALYSIS_LLM_TEMPERATURE: float = float(os.getenv("ANALYSIS_LLM_TEMPERATURE", "0.0"))
    ANALYSIS_CONTEXT_WINDOW: int = int(os.getenv("ANALYSIS_CONTEXT_WINDOW", "8192"))
    ANALYSIS_ANSWER_MAX_TOKENS: int = int(os.getenv("ANALYSIS_ANSWER_MAX_TOKENS", "1200"))

    # Loading limits.
    ANALYSIS_MAX_FILE_MB: int = int(os.getenv("ANALYSIS_MAX_FILE_MB", "100"))
    ANALYSIS_MAX_ROWS: int = int(os.getenv("ANALYSIS_MAX_ROWS", "1000000"))
    ANALYSIS_MAX_TABLES: int = int(os.getenv("ANALYSIS_MAX_TABLES", "50"))
    ANALYSIS_OUTPUT_DIR: str = os.getenv(
        "ANALYSIS_OUTPUT_DIR", os.path.join("outputs", "analysis"))

    # Narration can be turned off entirely; the statistics and report are produced
    # without any model, so the agent still works with Ollama stopped.
    ANALYSIS_NARRATION: bool = os.getenv("ANALYSIS_NARRATION", "true").strip().lower() \
        in ("1", "true", "yes", "on")
    # strict - a figure the model invented makes the narrative ungrounded and it is
    #          regenerated once, then dropped in favour of the computed report
    # warn   - the narrative is kept with the problem recorded
    # off    - no numeric verification (not recommended)
    ANALYSIS_GROUNDING: str = os.getenv("ANALYSIS_GROUNDING", "strict").strip().lower()

    # ==========================================
    # Reasoning Agent
    # ==========================================
    # Reuses llama3.2 on purpose: vision and analysis already hold it, so reasoning
    # adds no second model to a machine that cannot fit the set it has.
    REASONING_TEXT_MODEL: str = os.getenv("REASONING_TEXT_MODEL", TEXT_MODEL_DEFAULT)
    # low | medium | high. See agents/reasoning/effort.py for what each spends.
    # Medium costs one model call. Choose low when agents run concurrently: it makes
    # none at all and still answers from the deterministic engines.
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "medium").strip().lower()
    REASONING_LLM_TEMPERATURE: float = float(os.getenv("REASONING_LLM_TEMPERATURE", "0.0"))
    REASONING_CONTEXT_WINDOW: int = int(os.getenv("REASONING_CONTEXT_WINDOW", "8192"))
    REASONING_MAX_SECONDS: float = float(os.getenv("REASONING_MAX_SECONDS", "600"))
    # Seconds any one deterministic engine call may run before it is abandoned; a
    # symbolic integral can otherwise spin for minutes inside SymPy.
    REASONING_ENGINE_TIMEOUT: float = float(os.getenv("REASONING_ENGINE_TIMEOUT", "20"))
    # strict | warn | off. Strict refuses to present a narration whose figures were
    # never computed.
    REASONING_GROUNDING: str = os.getenv("REASONING_GROUNDING", "strict").strip().lower()
    REASONING_OUTPUT_DIR: str = os.getenv("REASONING_OUTPUT_DIR", "outputs/reasoning")

    # ==========================================
    # Research Agent
    # ==========================================
    # Reuses llama3.2, like vision, analysis and reasoning: a fifth model would not
    # fit in memory beside the four already installed.
    RESEARCH_TEXT_MODEL: str = os.getenv("RESEARCH_TEXT_MODEL", TEXT_MODEL_DEFAULT)
    # quick | standard | deep. See agents/research/depth.py for what each spends.
    # quick makes NO model call: it searches, reads pages and returns ranked sources
    # with their own words. That is the depth to use when agents run concurrently.
    RESEARCH_DEPTH: str = os.getenv("RESEARCH_DEPTH", "standard").strip().lower()
    RESEARCH_LLM_TIMEOUT: float = float(os.getenv("RESEARCH_LLM_TIMEOUT", "300.0"))
    RESEARCH_LLM_TEMPERATURE: float = float(os.getenv("RESEARCH_LLM_TEMPERATURE", "0.0"))
    RESEARCH_CONTEXT_WINDOW: int = int(os.getenv("RESEARCH_CONTEXT_WINDOW", "8192"))
    RESEARCH_ANSWER_MAX_TOKENS: int = int(os.getenv("RESEARCH_ANSWER_MAX_TOKENS", "1200"))
    RESEARCH_OUTPUT_LENGTH: str = os.getenv("RESEARCH_OUTPUT_LENGTH", "detailed")

    # strict - an answer whose citations or figures do not check out is replaced by
    #          the quotations that did verify
    # warn   - the answer is kept with the problems recorded
    # off    - no citation verification (not recommended: an unchecked citation makes
    #          an invented claim look sourced)
    RESEARCH_GROUNDING: str = os.getenv("RESEARCH_GROUNDING", "strict").strip().lower()

    # Network. Setting this false makes the agent answer from model knowledge only,
    # labelled as unsourced; useful for offline testing and for air-gapped runs.
    RESEARCH_ALLOW_NETWORK: bool = os.getenv(
        "RESEARCH_ALLOW_NETWORK", "true").strip().lower() in ("1", "true", "yes", "on")
    RESEARCH_REQUEST_TIMEOUT: float = float(os.getenv("RESEARCH_REQUEST_TIMEOUT", "20.0"))
    RESEARCH_PROVIDER_TIMEOUT: float = float(os.getenv("RESEARCH_PROVIDER_TIMEOUT", "25.0"))
    RESEARCH_FETCH_TIMEOUT: float = float(os.getenv("RESEARCH_FETCH_TIMEOUT", "20.0"))
    # Bounded because these are third-party servers: twenty simultaneous requests to
    # one domain is a crawler, not a reader.
    RESEARCH_FETCH_CONCURRENCY: int = int(os.getenv("RESEARCH_FETCH_CONCURRENCY", "4"))
    RESEARCH_MAX_PAGE_BYTES: int = int(os.getenv("RESEARCH_MAX_PAGE_BYTES", "5000000"))
    RESEARCH_MAX_PAGE_CHARS: int = int(os.getenv("RESEARCH_MAX_PAGE_CHARS", "40000"))
    RESEARCH_MAX_PDF_PAGES: int = int(os.getenv("RESEARCH_MAX_PDF_PAGES", "30"))
    RESEARCH_INCLUDE_ACADEMIC: bool = os.getenv(
        "RESEARCH_INCLUDE_ACADEMIC", "true").strip().lower() in ("1", "true", "yes", "on")
    RESEARCH_TAVILY_DEPTH: str = os.getenv("RESEARCH_TAVILY_DEPTH", "advanced")
    # Fraction of the question's content terms a source must mention to be kept.
    # Low: this drops results that are plainly about something else, not ones that
    # merely use different words. If it would drop everything, nothing is dropped.
    RESEARCH_MIN_RELEVANCE: float = float(os.getenv("RESEARCH_MIN_RELEVANCE", "0.15"))
    RESEARCH_OUTPUT_DIR: str = os.getenv("RESEARCH_OUTPUT_DIR", "outputs/research")

    # Identifies the software, never the operator: whatever is here is sent to every
    # site the agent reads, so it must not carry a personal address by default.
    #
    # Wikipedia's API etiquette policy requires a contact URL in this string and
    # answers 403 without one, so its keyless fallback stays unavailable until the
    # operator sets their own. That is deliberate -- inventing a plausible URL here
    # would satisfy the check by lying about who is making the request.
    RESEARCH_USER_AGENT: str = os.getenv(
        "RESEARCH_USER_AGENT",
        "MultiAgentBrain-ResearchAgent/1.0 (local multi-agent research assistant)")

    # ---- Search provider keys --------------------------------------------------
    # Read from the environment or the project's .env; never hardcoded here. Tavily
    # and Brave are optional: without either, web search falls back to Wikipedia and
    # the open academic indexes, all of which need no key.
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()
    BRAVE_SEARCH_API_KEY: str = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    SEMANTIC_SCHOLAR_API_KEY: str = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()

    # ==========================================
    # Writing Agent
    # ==========================================
    # Reuses llama3.2 again. The writing agent is the last task in a plan, so it
    # usually has the daemon to itself -- but it must also work with the daemon
    # stopped, which is why plain mode exists.
    WRITING_TEXT_MODEL: str = os.getenv("WRITING_TEXT_MODEL", TEXT_MODEL_DEFAULT)
    # plain | standard | full. See agents/writing/style.py.
    # plain makes NO model call: the whole document is assembled from the upstream
    # output contracts. Use it when agents run concurrently, or when the document
    # must be reproducible.
    WRITING_MODE: str = os.getenv("WRITING_MODE", "standard").strip().lower()
    # report | summary | brief. brief never calls the model: it is a status list.
    WRITING_FORMAT: str = os.getenv("WRITING_FORMAT", "report").strip().lower()
    WRITING_LLM_TIMEOUT: float = float(os.getenv("WRITING_LLM_TIMEOUT", "300.0"))
    # Write the requested document itself (documentation, article, report on a
    # subject). Off: always answer with a report on the run, as the agent did
    # originally. The run report is the fallback either way.
    WRITING_AUTHORING: bool = os.getenv(
        "WRITING_AUTHORING", "true").strip().lower() in ("1", "true", "yes", "on")
    WRITING_LLM_TEMPERATURE: float = float(os.getenv("WRITING_LLM_TEMPERATURE", "0.0"))
    WRITING_CONTEXT_WINDOW: int = int(os.getenv("WRITING_CONTEXT_WINDOW", "8192"))

    # strict - prose stating a figure no agent reported is rewritten, and dropped if
    #          the rewrite still does not check out
    # warn   - the prose is kept with the problem recorded in the document
    # off    - no narrative verification (not recommended: this agent's whole job is
    #          to report the run faithfully)
    WRITING_GROUNDING: str = os.getenv("WRITING_GROUNDING", "strict").strip().lower()
    WRITING_OUTPUT_DIR: str = os.getenv("WRITING_OUTPUT_DIR", "outputs/documents")

    # ==========================================
    # Local model serving (shared by every agent)
    # ==========================================
    # Concurrent requests allowed against the one Ollama daemon, across all agents.
    # The installed models do not fit in memory together, so letting parallel agents
    # ask at once makes Ollama evict and reload rather than answer. 0 disables the gate.
    # ======================================================================
    # Uploads (web dashboard)
    # ======================================================================
    # Where a file dropped on the dashboard is kept. Outside `outputs/`, which is
    # the agents' own workspace: an upload is the run's INPUT and deleting one must
    # never risk a produced artefact.
    # Where the scheduler writes a run's results, and the root the dashboard
    # will serve a produced file from. Anything outside the output tree is
    # listed on screen but never sent to the browser.
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "outputs")

    # Where tools that produce a file for the person put it. Inside the output
    # tree, so the dashboard can serve it without another rule.
    TOOL_OUTPUT_DIR: str = os.getenv("TOOL_OUTPUT_DIR",
                                     os.path.join("outputs", "files"))

    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", str(PROJECT_ROOT / "uploads"))
    # How long an upload survives. Counted from the moment it was received, written
    # into the upload's own metadata, so a restart cannot extend it.
    UPLOAD_TTL_HOURS: float = float(os.getenv("UPLOAD_TTL_HOURS", "24"))
    # Per-file size cap. A 2 GB CSV would be read into memory by pandas and take
    # the whole run with it, so the refusal belongs at the door.
    UPLOAD_MAX_MB: float = float(os.getenv("UPLOAD_MAX_MB", "64"))
    # How many live uploads to keep at once. The oldest are not evicted: a new
    # upload is refused instead, because silently deleting a file a person is about
    # to analyse is worse than telling them the shelf is full.
    UPLOAD_MAX_FILES: int = int(os.getenv("UPLOAD_MAX_FILES", "50"))
    # How often the server sweeps for expired uploads while it is running. The
    # sweep also runs at startup and before every list or save, so a file is never
    # served past its TTL even if the server was switched off for a week.
    UPLOAD_SWEEP_MINUTES: float = float(os.getenv("UPLOAD_SWEEP_MINUTES", "15"))

    OLLAMA_MAX_CONCURRENT_REQUESTS: int = int(
        os.getenv("OLLAMA_MAX_CONCURRENT_REQUESTS", "1"))

    # ---- How the local models share one CPU-only machine ---------------------
    # Every request loads its model with this context size. A different size for
    # the same model forces Ollama to reload it; see llm/ollama_client.py.
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    # How long a model stays loaded after its last request. Long enough that the
    # next run, and the next task in this one, do not pay the load again.
    OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

    # ---- The brain -----------------------------------------------------------
    # The model that plans. One call per goal, with the output schema enforced.
    BRAIN_MODEL: str = os.getenv("BRAIN_MODEL", TEXT_MODEL_DEFAULT)
    BRAIN_LLM_TIMEOUT: float = float(os.getenv("BRAIN_LLM_TIMEOUT", "240"))
    # Before planning, the request is rewritten into one clear, complete
    # instruction -- "it" resolved to the thing it means, every requirement
    # kept -- and each uploaded file is summarised. One model call; the plan is
    # made from the clarified request.
    #   auto   -- whenever files are uploaded or the wording needs it ("it",
    #             "this", very short, very long); a clear request is planned
    #             as typed, saving the call (about 20 s on this machine).
    #   always -- every request.
    #   off    -- never; the planner reads the raw wording.
    BRAIN_UNDERSTAND: str = os.getenv("BRAIN_UNDERSTAND", "auto").strip().lower()

    # ---- Reading uploaded files before planning -------------------------------
    # Every upload is read before the plan is made, so the planner knows what is
    # in it. Text, code and tables are read without a model; images and scanned
    # PDF pages need the vision model, which this turns on.
    FILE_READER_IMAGES: bool = os.getenv("FILE_READER_IMAGES", "true").strip().lower() in ("1", "true", "yes")
    # Scanned pages transcribed up front, per PDF. The vision agent can read the
    # rest later if a task needs them; this is only for understanding the file.
    FILE_READER_OCR_PAGES: int = int(os.getenv("FILE_READER_OCR_PAGES", "2"))
    FILE_READER_VISION_TIMEOUT: float = float(os.getenv("FILE_READER_VISION_TIMEOUT", "180"))
    # How much of each file's text every agent in the run is given.
    FILE_CONTEXT_CHARS: int = int(os.getenv("FILE_CONTEXT_CHARS", "12000"))

    # ---- key accessors ---------------------------------------------------------
    # A key left at its template value ("your_tavily_api_key") is not a key. Treating
    # it as one makes every search fail with an authentication error instead of
    # falling back to a provider that works, which is a confusing way to break.
    @staticmethod
    def _real_key(value: str) -> str:
        text = (value or "").strip()
        if not text:
            return ""
        lowered = text.lower()
        if lowered.startswith(("your_", "your-", "<", "replace_", "replace-",
                               "changeme", "xxx", "todo", "insert_")):
            return ""
        return text

    def tavily_key(self) -> str:
        return self._real_key(self.TAVILY_API_KEY)

    def brave_key(self) -> str:
        return self._real_key(self.BRAVE_SEARCH_API_KEY)

    def semantic_scholar_key(self) -> str:
        return self._real_key(self.SEMANTIC_SCHOLAR_API_KEY)

    def configured_search_providers(self) -> list:
        """Which web providers can actually be used right now."""
        providers = []
        if self.tavily_key():
            providers.append("Tavily")
        if self.brave_key():
            providers.append("Brave")
        providers.append("Wikipedia")   # always available, no key
        return providers


settings = Settings()