# Multi-Agent Orchestration System

A local AI operating system. You type a request, in plain words, optionally with
files attached. The system works out what is being asked, splits it into tasks,
decides which tasks can run in parallel and which must wait for others, hands each
one to a specialist agent, and gives you back the result: an answer, a program, a
document in the format you asked for, charts, or all of these.

Everything runs on your machine. The models are served by a local
[Ollama](https://ollama.com) daemon, and no file you upload is sent anywhere. The
system is designed for a CPU-only computer with 16 GB of RAM, so it uses small
models and loads at most two at a time.

**What it can do**

- Write and run code in **Python, Java, JavaScript, C and C++**. It can also convert
  code between languages, or fix code you upload.
- Write documents: documentation of code, tutorials, reports with citations,
  articles, summaries and emails. They are saved as **PDF, Word, Excel, Markdown,
  HTML or text**.
- **Read the files you upload**: PDF, Word, PowerPoint, Excel, CSV, JSON, code and
  images. It reads them *before* planning, so a request like "convert it into Java"
  is understood against what is actually in the file.
- Analyse data with real statistics, grouped queries and charts.
- Answer questions about a document, citing the pages the answer came from.
- Research the web and academic indexes, with verified citations.
- Reason through comparisons and decisions, and solve mathematics, logic and graph
  problems exactly.
- Read GitHub, a local git repository, Jira and Slack, all read-only.

---

## How a request flows

```text
 you ── request + uploaded files ──┐
                                   ▼
┌──────────────────────────── THE BRAIN (planning) ─────────────────────────────┐
│                                                                               │
│  1. File reader          reads every upload: text, code, tables, images       │
│         │                (no model; the vision model looks at images)         │
│         ▼                                                                     │
│  2. Request              restates the request as one clear instruction,       │
│     understanding        resolves "it"/"this" against the files, summarises   │
│         │                each file (1 model call, guarded)                    │
│         ▼                                                                     │
│  3. Planner              names the tasks, the agent for each, and what each   │
│         │                waits for (1 model call, JSON schema enforced)       │
│         │     └─ no usable reply ─► heuristic planner (no model)              │
│         ▼                                                                     │
│  4. Plan doctor          deterministic repairs: right agent for the           │
│         │                deliverable, one writer, writer last, formats ...    │
│         ▼                                                                     │
│  5. Dependency graph     DAG → stages (parallel where nothing waits)          │
│         ▼                                                                     │
│  6. Execution details    tools, timeout, retries, export formats per task     │
│                                                                               │
└────────────────────────────────────┬──────────────────────────────────────────┘
                                     │  ExecutionPlan (JSON, saved to disk)
                                     ▼
┌──────────────────────────── THE SCHEDULER (execution) ────────────────────────┐
│  capability gate → dependency manager → task executor → output manager        │
│  (what is possible)  (what is ready)     (route, tools,   (results, final      │
│                                           run, retry)      output, files)     │
└────────────────────────────────────┬──────────────────────────────────────────┘
                                     │  each task, with the files' content and the
                                     │  restated request in its context
       ┌──────────┬──────────┬───────┴──┬────────────┬────────────┐
       ▼          ▼          ▼          ▼            ▼            ▼
    coding     writing   research   reasoning   data analysis   vision
       │          │          │          │            │            │
       └──────────┴──── 16 native tools + 5 MCP servers ──────────┘
                                     │
                                     ▼
              final answer + files, downloadable from the dashboard
```

A worked example, run live on the target machine:

> *"convert it into Java and give me a proper understanding of how we can do the
> object oriented programming in Java with a summary and conversion to PDF"*
> (with a PDF containing a Python OOP program and its documentation)

1. **File reader.** It finds a 3-page PDF titled *Object-Oriented Principles in
   Python*. The PDF contains Python code defining `Animal`, `Dog`, `Cat` and
   `speak`, and the reader recovers the full listing with its indentation intact.
2. **Understanding.** The request is restated as *"Convert the Python code in
   python_oop_guide.pdf to Java code, provide a summary of object-oriented
   programming in Java, and generate a PDF document…"*.
3. **Plan.** T1 `coding_agent` converts the program to Java. T2 `writing_agent`
   writes the guide and saves it as a PDF, after T1.
4. **T1** writes `AnimalDemo.java`, compiles it with `javac`, runs it, and prints
   `Buddy says Woof!` and `Whiskers says Meow!`.
5. **T2** writes *Object-Oriented Programming in Java* from the real Java source, with
   one section per class, how to run the program, its real output, a summary, and
   the full source as an appendix. The result is a 39 KB PDF.

---

## Architecture in detail

### 1. The brain

Entry point: `AgentBrain.plan(goal, uploads)` in
[`multi_agent_brain/main.py`](multi_agent_brain/main.py).

#### 1.1 File reader — [`understanding/file_reader.py`](multi_agent_brain/understanding/file_reader.py)

Every upload is read before anything is decided about it. The reader uses the
vision agent's deterministic extractors, so everything it reports was physically
in the file. Each file becomes a `FileDigest`:

| Field | Content |
|---|---|
| `kind` | `document`, `data`, `code`, `image`, or `unreadable` (with the reason) |
| `title`, `outline` | Metadata title or first heading; every section heading |
| `text` | The extracted text. Code in it keeps its indentation |
| `code_blocks` | Every piece of source code: its language, the classes and functions it defines, and where it was found |
| `columns`, `rows`, `sample_rows` | For data files: the table's shape and its first rows |
| `description` | For images: what the vision model sees |
| `summary` | 2–3 sentences, written by the understanding step (`facts()` is the deterministic fallback) |

| Input | How it is read |
|---|---|
| PDF | PyMuPDF text layer. Code is found by its monospace font, and indentation stored as x-offsets is rebuilt. Up to `FILE_READER_OCR_PAGES` scanned pages are transcribed by the vision model |
| Word / PowerPoint / HTML / Markdown / text | python-docx, python-pptx and the HTML/Markdown parsers. Code is found by code styles, monospace runs, fences, or the shape of its lines |
| Excel / CSV / TSV / Parquet / JSON Lines | pandas: columns, row count, first rows, sheets |
| Source files (`.py`, `.java`, `.js`, `.c`, `.cpp`, …) | Read verbatim as one code block in the language of the extension |
| Images | Format and size. With `FILE_READER_IMAGES` on, a description from the local vision model (`moondream`) |

When a tutorial shows a program in fragments and also includes the full listing,
`combined_program()` returns the listing. Otherwise it joins the fragments in
document order. A file that cannot be read is reported, and never stops the run.

#### 1.2 Request understanding — [`understanding/request.py`](multi_agent_brain/understanding/request.py)

One structured-output call to the brain model, which:

1. summarises each uploaded file,
2. rewrites the request as one complete instruction. "It" and "this" are replaced by
   what they refer to, every requirement is kept, and nothing is added,
3. lists the deliverables and gives the main one a title.

The rewrite is checked before it is used, because a small model asked to rephrase
sometimes changes the meaning:

| Check | On failure |
|---|---|
| Every programming language the person named is still there | rewrite discarded |
| No file format was added that the person did not ask for | rewrite discarded |
| A requested format is missing | restored ("Save it as PDF.") |
| It restates the request rather than answering it (no code, not an essay) | rewrite discarded |

When a rewrite is discarded, the person's own words are planned. Uploaded file
names are masked whenever formats are read, so "the program in guide.pdf" is not
taken as a request for a PDF.

`BRAIN_UNDERSTAND` controls when this step runs:

- **`auto`** (default): runs when files are uploaded or when the wording is vague
  ("it", "this", "the file", very short, very long or run-on). A clear request is
  planned as typed, which saves about 20 s.
- **`always`**: runs on every request.
- **`off`**: never runs.

#### 1.3 Planner — [`planning/planner.py`](multi_agent_brain/planning/planner.py)

One call to the brain model (`BRAIN_MODEL`, default `qwen2.5:3b`). The prompt gives
it:

- the six agents, with what each does, what to use it for, and what *not* to give it,
- eight rules,
- six worked examples, including a conversion from an uploaded file and a question
  about one,
- the restated request, the person's own words, and one line per uploaded file.

It returns `{id, agent, instruction, depends_on}` per task, at most five tasks.
Ollama enforces the JSON schema, and `agent` is an enum of the six agent names, so
the model cannot name an agent that does not exist. Capabilities and tools are not
the model's business; they are read from the agent it chose.

If the model is unreachable, or its reply is unusable twice,
[`planning/heuristic_planner.py`](multi_agent_brain/planning/heuristic_planner.py)
builds the plan from the request's wording, with no model. It orders the work as:
analyse data → read documents → research → reason → code → write.

#### 1.4 Plan doctor — [`planning/plan_doctor.py`](multi_agent_brain/planning/plan_doctor.py)

Deterministic repairs. Every change is recorded in the plan's notes, and the plan's
source becomes `model+doctor`.

| # | Rule |
|---|---|
| 1 | An unknown agent name is mapped to a real agent, or chosen from what the task produces |
| 2 | A task that produces code goes to the coder, and one that produces a document goes to the writer. What a task produces is read from its grammar by [`planning/deliverable.py`](multi_agent_brain/planning/deliverable.py): the noun phrase after the leading verb, up to the first modifier. "Generate **code** explaining OOP" → code. "Generate **documentation** for the code" → document. "Convert … **into Java**" → code |
| 3 | A data-analysis or vision task with no file is reassigned |
| 3b | A vision task that only reads a file already read before planning is dropped. Its dependents get the file content directly |
| 4 | A task that only saves another task's document ("convert it to PDF") is merged into the writer |
| 5 | Two writing tasks in a chain become one. A coding task that only adds tests or docstrings joins the code task |
| 6 | If a document or file was requested and no task writes it, a writer is added |
| 7–8 | The writer goes last and depends on every producer. Nothing waits on the writer |
| 9 | Cycles are broken by dropping edges that point forward in the list |
| 10 | The requested formats (`pdf`, `docx`, `xlsx`, `md`, `html`, `txt`) are attached to the writing task as data |

#### 1.5 Execution plan

The tasks and edges become a NetworkX DAG, and
[`planning/execution_planner.py`](multi_agent_brain/planning/execution_planner.py)
groups the tasks into stages (`parallel: true` where nothing in a stage waits on
another). Each task is filled in from its agent:

| Field | Source |
|---|---|
| `required_capabilities` | Fixed per agent (`code_generation`, `writing`, `web_research`, …) |
| `required_tools` | `planning.agent_selector.tools_for()`. It only adds; for example, `document_export` for a task that must save a file |
| `input_schema.export_format` | The formats from rule 10 |
| `timeout` | coding 1440 s (covers the fallback coder), research/vision/writing 900 s, analysis/reasoning 600 s |
| `max_retries` | research 2 attempts, others 1 (coding and writing repair internally) |
| `always_run` | Only the final writing task, when there is more than one task. It writes up whatever succeeded, even if something before it failed |

The plan, including `dependency_graph.understanding` (the restated request and what
each file holds), is saved to `outputs/generated_plans/<plan_id>.json`. It can be
replayed from the dashboard without re-planning.

### 2. The scheduler

[`scheduler/scheduler.py`](multi_agent_brain/scheduler/scheduler.py), assembled with
every agent and tool by [`runtime.build_system()`](multi_agent_brain/runtime.py).

**Capability gate** ([`planning/capability_gate.py`](multi_agent_brain/planning/capability_gate.py)).
Before the first task starts, the whole plan is checked against what the
registered agents can do. A task that asks for an act no agent performs (booking,
sending, paying, signing in), or that no agent can be routed to, is marked
`UNSUPPORTED`. So are the tasks that depend on it. Everything else still runs, and
the gap is written into the final output. A task that merely *mentions* such an act
is left alone: "write a function that sends an email" is a coding task.

**Task states.** A task moves from `PENDING` through `WAITING_FOR_DEPENDENCIES` and
`READY` to `RUNNING`, and ends as `SUCCEEDED`, `FAILED`, `BLOCKED` or `UNSUPPORTED`:

| State | Means | What to do |
|---|---|---|
| `FAILED` | It broke | Retry, or fix the cause |
| `BLOCKED` | Something it depended on failed | Fix what came before it |
| `UNSUPPORTED` | It was never possible here | Do this part another way |

**Dependency manager** ([`scheduler/dependency_manager.py`](multi_agent_brain/scheduler/dependency_manager.py)).
It unions edges from `dependency_graph.edges`, adjacency maps and each task's
`dependencies`, and ignores the plan's metadata keys. Independent branches run
concurrently, up to `--max-concurrent` tasks (default 5). When a task fails, its
dependents are `BLOCKED` and unrelated branches continue. An `always_run` task waits
only for its dependencies to *finish*, in whatever state.

**Task executor** ([`scheduler/task_executor.py`](multi_agent_brain/scheduler/task_executor.py)).
For each ready task, it:

1. **Routes it.** [`scheduler/agent_selector.py`](multi_agent_brain/scheduler/agent_selector.py)
   honours the planned `agent_type` when that agent can run the task's tools. A
   defaulted type goes through capability scoring instead. A task whose output is a
   file always goes to an agent that can write one, and a task whose deliverable is
   code stays on the coder even when that code generates a PDF.
2. **Hands it tools.** It gets the agent's own `usable_tools`, plus anything the plan
   granted.
3. **Builds its context** (`ExecutionContext`): the goal, the task, `resolved_inputs`
   from the input resolver, the tools, and the run metadata. That metadata holds
   `uploads`, `file_context` (every upload as the reader read it), `request_brief`
   (the restated request and title) and `capability_gaps`.
4. **Runs it** inside a per-agent slot. Every agent declares `max_concurrency = 1`,
   and waiting for the slot does not count against the task's timeout. It then
   applies the task's timeout, and retries with exponential backoff (1 s, 2 s, …).

**Input resolver** ([`scheduler/input_resolver.py`](multi_agent_brain/scheduler/input_resolver.py)).
It passes each dependency's status, output, artifacts and `output_contract` to the
dependent task under `resolved_inputs["upstream"][task_id]`. The plan's static
`input_schema` values are merged in too.

**Output manager** ([`scheduler/output_manager.py`](multi_agent_brain/scheduler/output_manager.py)).
It stores every `TaskResult`, picks the final output (the last writer's document),
and writes `outputs/<plan_id>_result.json`.

**Events.** Every state change is emitted on `scheduler/events.EventSystem`. The
dashboard subscribes to them; they never change how a plan runs.

### 3. The agents

Each agent owns its domain end to end and publishes a versioned `output_contract`
in its result metadata. That contract is what downstream tasks read. One principle
runs through all six: **the deterministic part decides, and the model only words
it.** If the model cannot be reached, you lose the wording, never the findings.

| Agent | Reads | Does | Produces | Grounding |
|---|---|---|---|---|
| **Coding** | Task, upstream code, uploaded programs, git state | Writes code in the target language, runs it, repairs one real fault | Source file(s), stdout, a verification note | The program is actually run. A failure is classified before any repair |
| **Writing** | Upstream results, uploaded files, the restated request | Writes the requested document and exports it | `document.md` plus PDF/DOCX/XLSX/HTML/TXT | Code and references are pasted verbatim, and a citation that points at no source is removed |
| **Research** | The web, academic indexes, named repos, issues and channels | Searches, fetches and reads pages, answers with citations | An answer with numbered sources | Every quote is matched against its source; figures must trace to a quote |
| **Reasoning** | Its question | Compares, decides, solves maths, logic, graphs and statistics | A verdict with its evidence | Results are recomputed by the engines; the narration is checked for invented figures |
| **Data analysis** | CSV, TSV, Excel, JSON, Parquet, and tables inside Word and PDF | Profiling, statistics, correlations, outliers, grouped SQL, charts | A report, figures, data files | Every figure is computed with pandas/numpy and checked back |
| **Vision** | PDF, Word, PowerPoint, Excel, HTML, text, images | Answers questions over documents; splits, merges, rotates and extracts PDF pages | An answer with page citations | Quotes are checked against the document |

#### Coding agent — [`agents/coding/`](multi_agent_brain/agents/coding/)

- **Language.** The target language is read from the task, then the restated
  request, then the person's words, using
  [`utils/languages.py`](multi_agent_brain/utils/languages.py). "Convert the Python
  code into Java" → Java. Python is the default.
- **Inputs.** An uploaded program is given to the model in full, with a short
  excerpt of the prose around it. An uploaded Python script with a
  fix/improve/refactor task becomes the file to change, and gets a baseline run.
- **Running.** Python runs in the sandbox (`python_executor`). Docker is used when
  available (`--network none`, 256 MB); otherwise a restricted host process with a
  scrubbed environment and a hard timeout. Java, JavaScript, C and C++ are compiled
  and run by `code_runner` in the task's own workspace. Other languages (C#, Go,
  Rust, Kotlin, TypeScript, …) are written and delivered with a note that they were
  not run.
- **Deliver mode** (`CODING_DELIVERY=deliver`, the default). It writes the code, runs
  it once, and hands it over with a one-line note on what the run found. A failure
  is first classified by [`diagnosis.py`](multi_agent_brain/agents/coding/diagnosis.py):

  | Kind | Example | Repaired? |
  |---|---|---|
  | `code` | Syntax error, compile error, exception | Once |
  | `environment` | Missing package, binary, input file or toolchain | Never; reported with the fix ("pip install …") |
  | `policy` | Network, spawning programs, deleting files, reading the keyboard | Never; delivered unrun |
  | `timeout` | Still running at the sandbox limit | Never |

  `CODING_DELIVERY=strict` makes the program run clean and pass generated tests, or
  the task fails.
- **Models.** `qwen2.5-coder:7b`. If it stalls past `CODING_LLM_TIMEOUT` (memory
  pressure), the work moves to `qwen2.5-coder:3b` for 15 minutes.

#### Writing agent — [`agents/writing/`](multi_agent_brain/agents/writing/)

- **Authoring** ([`author.py`](multi_agent_brain/agents/writing/author.py)) is the
  default path. It gathers its material:
  - the program's real source and output (fenced in its real language),
  - research answers with their sources,
  - analysis figures,
  - the uploaded files' content.

  It then has the model write the requested kind of document from that material:
  code documentation, tutorial, report, summary, article, essay, email, letter,
  README or notes. The kind is chosen from the task, the restated request and the
  person's own words.
- **Exact copies.** The full program and its real output are appended verbatim. The
  reference list is built from the sources actually read. A program that did not run
  is never presented as working.
- **Retries and fallback.** A draft that is too short, is a refusal, or never
  mentions the code it documents is retried once. If that fails, the reporter
  writes the document instead.
- **Reporter** ([`ledger.py`](multi_agent_brain/agents/writing/ledger.py),
  [`composer.py`](multi_agent_brain/agents/writing/composer.py)). It writes what was
  done, what was not, and what is outstanding, from the task records. It is used
  directly only for an explicit status report. Modes are `plain | standard | full`
  and formats `report | summary | brief`; `plain` and `brief` make no model call.
- **Export.** It saves the formats the plan states, or the formats the task's
  wording asks for, through `document_export`. It writes at most two files, and
  `document.md` is always kept.

#### Research agent — [`agents/research/`](multi_agent_brain/agents/research/)

- **Search.** Web search through Tavily or Brave when a key is set, otherwise
  Wikipedia. Academic search through OpenAlex, Crossref, arXiv and Semantic Scholar.
- **Reading.** Pages and PDFs are fetched through `netguard`, which refuses loopback,
  link-local and private addresses. They are chunked, the relevant passages are
  retrieved, and the answer is written with citations that are verified against the
  quotes.
- **Named sources.** A GitHub repository, Jira issue key or Slack channel named in
  the task is read through MCP and cited like any other source
  ([`agents/integrations.py`](multi_agent_brain/agents/integrations.py)). Matching is
  deterministic: `ENG-412`, `#platform-team`, `github.com/x/y`.
- **Depth.** `quick | standard | deep`. `quick` makes no model call.
  Time-sensitive questions read `current_datetime` and record an `as_of` date.

#### Reasoning agent — [`agents/reasoning/`](multi_agent_brain/agents/reasoning/)

It interprets the question, plans subtasks and runs them on deterministic engines:
SymPy maths, logic, NetworkX graphs, and numeric statistics. The model only words
the result, and the result is verified against what the engines computed. Effort is
`low | medium | high`; `low` makes no model call.

#### Data analysis agent — [`agents/analysis/`](multi_agent_brain/agents/analysis/)

- **Inputs.** It loads every table it is given. Tables inside Word and PDF files
  each become a frame, and the cell text is coerced back to numbers.
- **Analysis.** It profiles the data, computes statistics, correlations and
  outliers, and answers grouped questions ("by region") with SQL built from column
  names that exist. That query is printed beside its result.
- **Output.** It draws up to three charts chosen from the statistics, and can hand
  back cleaned data as a spreadsheet.

#### Vision agent — [`agents/vision/`](multi_agent_brain/agents/vision/)

- **Reading.** It extracts the document deterministically and chunks it.
  Retrieval is hybrid: BM25 plus `all-MiniLM-L6-v2` embeddings, and BM25 alone if
  the embedding model is unavailable.
- **Answering.** It answers from the retrieved excerpts with page citations.
  Scanned pages and images are read by `moondream`.
- **Page work.** Requests to merge, split, rotate or extract pages are done with
  `pdf_toolkit`, with no model.
- **Choosing a file.** When several documents are uploaded and the task names none,
  it lists them rather than guessing.

### 4. Tools — [`tools/`](multi_agent_brain/tools/)

There are 16 native tools and 5 MCP servers, each reaching the agents as one tool.
Every tool publishes a JSON Schema for its arguments, and the schema is checked
before the tool runs. An agent declares `supported_tools` (required) and
`optional_tools`. A test keeps those declarations equal to the tools the agent's
code actually calls.

| Tool | What it does | Called by |
|---|---|---|
| `web_search` | Tavily / Brave, else Wikipedia | research |
| `web_fetch` | Downloads a page or PDF and returns its text (through `netguard`) | research |
| `file_reader` / `file_writer` | Read or write a file in the sandbox workspace | coding, analysis, vision / coding, writing |
| `file_search` | Finds files by glob, and by regex inside them | analysis, vision |
| `python_executor` | Runs a Python script in the sandbox | coding |
| `python_test_runner` | Runs assert-based tests in the sandbox | coding |
| `code_runner` | Compiles and runs Java (`javac` + `java`), JavaScript (`node`), C/C++ (`gcc`/`g++`) | coding |
| `document_export` | Markdown → PDF (ruled tables, indented code), DOCX, XLSX (numeric cells), HTML, MD, TXT | writing |
| `chart_renderer` | 8 chart types to PNG | analysis |
| `sql_query` | Read-only SQL over CSV/JSON/SQLite (writes are denied by sqlite's authorizer) | analysis |
| `calculator` | Exact arithmetic and algebra with SymPy; never `eval` | analysis |
| `current_datetime` | The date in any time zone, with offsets | research, reasoning |
| `table_convert` | Any table (including from Word/PDF) → CSV, TSV, XLSX, JSON, JSONL, MD | analysis, writing |
| `archive_extract` | Lists or extracts .zip/.tar safely (path checks, size caps) | analysis, vision |
| `pdf_toolkit` | Merge, split, extract pages, rotate, inspect | vision, writing |

Files written by tools go to `outputs/files`, inside the output tree, so they can be
downloaded from the dashboard.

### 5. MCP servers — [`mcp/`](multi_agent_brain/mcp/)

The system is an MCP client: JSON-RPC 2.0 over stdio, implemented in
[`mcp/client.py`](multi_agent_brain/mcp/client.py) and
[`mcp/protocol.py`](multi_agent_brain/mcp/protocol.py). Five servers ship with the
project, and any third-party stdio server can be declared in `mcp_servers.json`
(start from `mcp_servers.example.json`).

| Server | Reads | Setup | Called by |
|---|---|---|---|
| `git` | A local repository: log, diff, status, blame, contributors, a file at any revision | none | coding |
| `github` | Repos, README, files, issues, PRs, commits, search | none for public repos (`GITHUB_TOKEN` optional) | research |
| `jira` | Projects, issues, comments, JQL | site URL + API token | research |
| `slack` | Channels, history, threads, search | bot token | research |
| `http_api` | Declared HTTP APIs only | base-URL allowlist | research |

- **One stable tool per server.** Each server's actions are *declared* in
  [`mcp/catalog.py`](multi_agent_brain/mcp/catalog.py), not discovered at runtime.
  A server that will not start is then a tool error on a correctly routed task, not
  a plan that cannot be routed.
- **Read-only by construction.**
  - The GitHub helper issues only `GET` requests. Jira and Slack are read-only too.
  - `git` runs a fixed allowlist of subcommands and refuses any argument that starts
    with `-`.
  - `http_api` re-checks every resolved path against its declared base and does not
    follow redirects. `POST` needs the base named in a second setting.
- **Secrets.** Tokens are read by the server subprocess and appear in no log, URL or
  result.
- **Cleanup.** Every server a run starts is stopped when the run ends.

### 6. The dashboard — [`ui/`](multi_agent_brain/ui/)

The web dashboard (Starlette + websockets, bound to `127.0.0.1`) and the terminal
view (Rich) are two renderers of one `RunSession`
([`ui/bus.py`](multi_agent_brain/ui/bus.py)), fed by the scheduler's events. You can
type a request or replay a saved plan, then watch each task's agent, state and time,
and the run log. The log includes `FILE_READ`, `FILE_SUMMARY` and
`REQUEST_UNDERSTOOD`, so you can see what the plan was made from. One run happens
at a time.

**Uploads** ([`uploads/store.py`](multi_agent_brain/uploads/store.py)):

```text
POST   /api/uploads          multipart, one or many files -> ids
GET    /api/uploads          what is held, and the rules
DELETE /api/uploads/{id}     remove one now
```

- **Accepted types.** The allowlist is read from the agents' own readers (46
  extensions).
- **Storage.** Each upload goes in its own random-id directory, and its name is
  reduced to one safe path component. Ids are resolved to paths on the server; the
  browser never sends a path.
- **Expiry.** An upload is deleted `UPLOAD_TTL_HOURS` (24) after it arrives. The
  expiry is stored with the upload, so the promise is 24 hours of wall-clock time,
  not of server uptime.
- **Limits.** `UPLOAD_MAX_MB` (64) per file and `UPLOAD_MAX_FILES` (50) in the store.

**Downloads** ([`ui/artifacts.py`](multi_agent_brain/ui/artifacts.py)):

```text
GET /api/artifact?path=...          download
GET /api/artifact?path=...&view=1   open in a tab (PDF, images, text only)
```

- **What is served.** Only files inside an output root are served, checked after
  `realpath`. Files the run merely *read* are listed but not served.
- **What is offered first.** The files the request asked for are listed first, under
  *your files*, taken from each agent's `exported_paths`; working files follow.
- **Safety.** Exported HTML always downloads and is never rendered in the
  dashboard's origin. Every response carries `nosniff`.

### 7. Models and memory

| Role | Model | Notes |
|---|---|---|
| Brain (understanding + planning), writing, research, reasoning, analysis, vision text | `qwen2.5:3b` (`TEXT_MODEL`) | Best planner in the benchmark (14/14 with the plan doctor, about 11 s a plan); small KV cache |
| Coding | `qwen2.5-coder:7b` (`CODING_LLM_MODEL`) | About 65 s per program when warm |
| Coding, under memory pressure | `qwen2.5-coder:3b` (`CODING_FALLBACK_MODEL`) | About 27 s per program; takes over on a stall |
| Images and scanned pages | `moondream` (`VISION_IMAGE_MODEL`) | Describes well; reads text only approximately |
| Document retrieval embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | Optional; BM25 works without it |

- **Shared settings.** Every request uses the same `OLLAMA_NUM_CTX` (8192) and
  `OLLAMA_KEEP_ALIVE` (30m), because a different context size forces Ollama to
  reload the model.
- **Concurrency.** `OLLAMA_MAX_CONCURRENT_REQUESTS=1` serialises model calls across
  agents. A run keeps at most the 3B text model and the coder resident.

Typical end-to-end times on a CPU-only i7 with 16 GB RAM:

| Request | Time |
|---|---|
| An email | about 20 s |
| Planning alone | 10–70 s |
| Code + documentation PDF | about 3.5 min |
| Converting an uploaded program to Java + PDF guide | about 8 min |

---

## Getting started

**Requirements**

- Python 3.12.
- [Ollama](https://ollama.com).
- Optional: a JDK, Node.js and gcc/g++, so that converted Java, JavaScript and C/C++
  code can be compiled and run.
- Optional: Docker, for the stricter Python sandbox.

```bash
python -m venv venv
venv\Scripts\activate                 # Windows  (source venv/bin/activate elsewhere)
pip install -r requirements.txt

ollama pull qwen2.5:3b
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:3b
ollama pull moondream

copy .env.example .env                # optional; every setting has a default
```

**Run**

```bash
python -m multi_agent_brain.ui                     # web dashboard: http://127.0.0.1:8000
python -m multi_agent_brain.ui --port 8080
python -m multi_agent_brain.ui --tui "your request"
python -m multi_agent_brain.ui --tui --plan test_outputs/analysis_plans/plan_six_agents.json

python -m multi_agent_brain.main "your request" --file report.pdf   # plan only -> multi_agent_brain/outputs/
python -m multi_agent_brain.scheduler_main <plan.json> --max-concurrent 3   # execute a saved plan
```

- On Windows, set `PYTHONIOENCODING=utf-8` so the console prints dashes and quotes
  correctly.
- Restart the dashboard after changing the code. The page reloads from disk, but the
  server's routes do not.

---

## Configuration

Copy `.env.example` to `.env`. Everything is optional:

- **No search API keys:** research falls back to Wikipedia, OpenAlex, Crossref and
  arXiv.
- **No Ollama:** every agent degrades to its deterministic output and says so.

| Area | Settings |
|---|---|
| Models | `TEXT_MODEL`, `BRAIN_MODEL`, `CODING_LLM_MODEL`, `CODING_FALLBACK_MODEL`, `VISION_IMAGE_MODEL`, per-agent `*_TEXT_MODEL` overrides |
| Ollama | `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_MAX_CONCURRENT_REQUESTS` |
| Understanding | `BRAIN_UNDERSTAND` (`auto`/`always`/`off`), `FILE_READER_IMAGES`, `FILE_READER_OCR_PAGES`, `FILE_READER_VISION_TIMEOUT`, `FILE_CONTEXT_CHARS` |
| Coding | `CODING_DELIVERY` (`deliver`/`strict`), `CODING_LLM_TIMEOUT`, `SANDBOX_BACKEND` (`auto`/`docker`/`restricted`), `SANDBOX_TIMEOUT` |
| Writing | `WRITING_AUTHORING`, `WRITING_MODE`, `WRITING_FORMAT`, `WRITING_OUTPUT_DIR` |
| Research | `RESEARCH_DEPTH`, `TAVILY_API_KEY`, `BRAVE_SEARCH_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `RESEARCH_USER_AGENT`, `RESEARCH_ALLOW_NETWORK` |
| Reasoning | `REASONING_EFFORT` |
| Uploads | `UPLOAD_DIR`, `UPLOAD_TTL_HOURS`, `UPLOAD_MAX_MB`, `UPLOAD_MAX_FILES` |
| MCP | `mcp_servers.json`; `GITHUB_TOKEN`; `JIRA_BASE_URL`, `JIRA_EMAIL`, `JIRA_API_TOKEN`; `SLACK_BOT_TOKEN` |

Depth and effort can also be set per task in a plan's `input_schema`, for example
`{"depth": "quick"}`.

---

## Project layout

```text
multi_agent_brain/
├── main.py                 AgentBrain: read files → understand → plan → doctor → ExecutionPlan
├── runtime.py              build_system(): agents + tools + scheduler, wired once
├── scheduler_main.py       execute a saved plan from the command line
├── config.py               every setting, read from .env
├── understanding/          file_reader.py (FileDigest), request.py (Brief, guards)
├── planning/               planner, plan_doctor, deliverable, heuristic_planner,
│                           execution_planner, agent_selector, capability_gate
├── scheduler/              scheduler, task_executor, dependency_manager, input_resolver,
│                           output_manager, agent_selector, retry_manager, events
├── agents/
│   ├── coding/             generator, validator, diagnosis, prompts
│   ├── writing/            author, findings, ledger, composer, style
│   ├── research/           planner, providers (web, academic, fetch), citations, netguard
│   ├── reasoning/          interpreter, planner, engines (math, logic, graph, numeric), verifier
│   ├── analysis/           tabular, analytics, grouped (SQL), charts, insights
│   ├── vision/             extractors, chunker, retriever, grounding, vision_backend
│   ├── base.py             BaseAgent; helpers for uploads, file context, request brief
│   ├── capabilities.py     one capability vocabulary, read from the agent classes
│   ├── deliverables.py     what counts as a request for a file, and in which format
│   └── integrations.py     when to consult GitHub / Jira / Slack / git
├── tools/                  the 16 native tools; sandbox.py (Docker / restricted host)
├── mcp/                    client, protocol, gateway, catalog, servers/
├── llm/                    Ollama clients, coder fallback provider
├── uploads/                the 24-hour upload store
├── ui/                     web dashboard (server, static/), terminal view, RunSession
├── utils/                  languages.py (detect / guess / run languages), logging, JSON parsing
├── embeddings/             sentence-transformer provider (EMBEDDING_MODEL) for vision retrieval
├── dependency/             graph builder + validator (used); candidate generator and pairwise
│   decomposition/          dependency reasoner, and the task decomposer, are the earlier
│                           planning pipeline -- off the main path, kept for their tests
└── tests/                  the test suite
outputs/                    documents/, coding_workspace/, analysis/, research/, reasoning/,
                            files/, generated_plans/, <plan_id>_result.json
uploads/                    uploaded files (deleted after 24 h)
```

---

## Tests

```bash
PYTHONIOENCODING=utf-8 python -m pytest multi_agent_brain/tests -q
```

About 1,740 tests. They need no Ollama: every model is scripted. Tests that compile
Java or run Node are skipped where the toolchain is missing. Notable suites:

| Suite | Covers |
|---|---|
| `test_understanding.py` | File reader, request restating and its guards, multi-language coding, plan doctor on uploads |
| `test_brain.py` | Planner, plan doctor, heuristic benchmark of 14 requests |
| `test_authoring.py` | Document authoring |
| `test_coding_*` | The coding agent |
| `test_mcp.py` | MCP servers, run as real subprocesses |
| `test_uploads.py` | The upload store's safety rules |

---

## Limits

- **It cannot act in the world.** It cannot book, buy, send, pay or sign in. Such
  tasks are marked `UNSUPPORTED`, and the rest of the request still runs.
- **The reasoning agent sees only its own question.** It does not read uploaded
  files or upstream results. Word problems outside its engines' patterns (for
  example, catch-up speed problems) can be refused rather than answered.
- **Small models make small slips.** The 3B writer occasionally paraphrases a code
  snippet inexactly. The appendix always holds the exact program.
- **Images rely on `moondream`.** For dense scanned text, a stronger vision model
  set as `VISION_IMAGE_MODEL` reads better.
- **It runs on a CPU.** Multi-task runs take minutes, and only one run happens at a
  time.
