# Knowledge Graph Memory

> Status: **implemented** on branch `openharness_memory_hook`.
> Scope: a lightweight, self-populating knowledge graph that sits alongside the existing
> flat `MEMORY.md` memory subsystem.
>
> Where the as-built code diverges from the original plan, the section says so inline and
> the [appendix](#appendix--deviations-from-the-original-brief) lists every deviation.

## Quick start

```
/kg init          # register the capture hook in settings.json
                  # restart the session, then use the agent normally
/kg stats         # confirm the graph is filling
/kg loader.py     # query an entity
```

The model reaches the same data through the `kg_query` tool, which it is told about in the
session-start prompt.

---

## Table of contents

1. [What a knowledge graph is](#1-what-a-knowledge-graph-is)
2. [The problem](#2-the-problem)
3. [The solution in one paragraph](#3-the-solution-in-one-paragraph)
4. [Existing extension points (verified)](#4-existing-extension-points-verified)
5. [Architecture](#5-architecture)
6. [Data model](#6-data-model)
7. [Extraction rules](#7-extraction-rules)
8. [File-by-file specification](#8-file-by-file-specification)
9. [Configuration](#9-configuration)
10. [Worked end-to-end example](#10-worked-end-to-end-example)
11. [Query semantics and output format](#11-query-semantics-and-output-format)
12. [Test plan](#12-test-plan)
13. [Build order](#13-build-order)
14. [Performance budget](#14-performance-budget)
15. [Risks and mitigations](#15-risks-and-mitigations)
16. [Explicit non-goals](#16-explicit-non-goals)
17. [Demo script](#17-demo-script)

---

## 1. What a knowledge graph is

*(Written for a reader who has never encountered the term. Skip if you have.)*

Today OpenHarness memory is **prose in files**. For this repository the memory directory
resolves to:

```
~/.openharness/data/memory/OpenHarness-e60bdec90b7c/
  MEMORY.md                       ← index: one bullet per memory file
  openharness-extension-work.md   ← a paragraph of English
```

A paragraph is excellent for a human to read and for injecting into a prompt. It is useless
for answering *"what else is connected to this thing?"* — because nothing inside a paragraph
is **connected** to anything else. It is one opaque blob of text.

A knowledge graph stores the same information as **things** and **links between things**.

- A **node** is a thing. `query.py` is a node. `TimeoutError` is a node. `HookRegistry` is a node.
- An **edge** is a labelled arrow between two nodes.
  `loader.py --defines--> HookRegistry`. `test_priority.py --raised--> AssertionError`.

That is the whole concept. Two collections: nodes and edges.

### Tiny worked example

Suppose during one session the agent does three things:

1. Reads `src/openharness/hooks/executor.py`
2. Edits `src/openharness/hooks/loader.py`
3. Runs `pytest`, which fails with `AssertionError` inside `tests/test_hooks/test_priority.py`

**Flat memory** would record, at best: *"Worked on hook priority; a test failed."*

**A graph** records:

```
NODES
  file:src/openharness/hooks/executor.py
  file:src/openharness/hooks/loader.py
  file:tests/test_hooks/test_priority.py
  error:AssertionError
  function:HookRegistry

EDGES
  file:loader.py         --co_occurs_with--> file:executor.py      (weight 1)
  file:test_priority.py  --raised-->         error:AssertionError  (weight 1)
  file:test_priority.py  --co_occurs_with--> file:loader.py        (weight 1)
  file:loader.py         --defines-->        function:HookRegistry
```

Three weeks later, in a brand-new session, you run `/kg AssertionError` and get:

```
error:AssertionError                          seen 4x · last 2026-08-06
  ← raised by      tests/test_hooks/test_priority.py     3x
  ↔ co-occurs      src/openharness/hooks/loader.py       4x
```

You have just learned *"whenever this test blows up, someone had recently touched
loader.py"* — a fact that **no single memory file ever wrote down**. It emerged from
counting the connections.

That is the entire value proposition: **a graph answers questions nobody thought to write
the answer to.**

The "lightweight" qualifier matters. No graph database, no Neo4j, no embeddings, no NLP.
One JSON file, a handful of regexes, and a dictionary merge.

---

## 2. The problem

Three concrete, verifiable gaps in the memory subsystem as it exists today.

### 2.1 Memory is written deliberately, by a model, and therefore rarely

[`add_memory_entry`](../src/openharness/memory/manager.py) is reached from exactly two
places: the `/memory add` slash command and `extract_memories_from_turn`. Both require the
model to *decide* something is worth remembering and to spend tokens writing it.

Everything else the agent observes — every file it opened, every stack trace it read, every
test that failed — evaporates when the session ends. That exhaust is the raw material this
feature captures, for free.

### 2.2 Retrieval returns documents, not relationships

`select_relevant_memories` in [`memory/relevance.py`](../src/openharness/memory/relevance.py)
shortlists memory files by keyword heuristic and optionally reranks them with a model. It
returns whole *documents*. It structurally cannot answer "what is related to X", because
relatedness is never stored anywhere.

### 2.3 No structure means no traversal

There is today no way to ask "which files keep changing together?" or "which files are
implicated whenever this error appears?". The data needed to answer both flows through
[`engine/query.py`](../src/openharness/engine/query.py) on **every single tool call** and is
discarded immediately.

---

## 3. The solution in one paragraph

Add a second, **structured** memory store that lives beside `MEMORY.md` (never replacing
it), populates itself automatically from a `post_tool_use` hook using rule-based extraction
(no model calls, no tokens), and exposes two read paths: a `/kg <entity>` slash command for
humans and a `kg_query` tool for the model. A compact graph summary is injected at session
start so the model knows the store exists.

---

## 4. Existing extension points (verified)

Everything in this section was read from the source on branch point `9b2efd7`.

### 4.1 The `post_tool_use` hook fires with a fixed payload

[`engine/query.py`](../src/openharness/engine/query.py) — inside `_execute_tool`, immediately
after the tool returns:

```python
if context.hook_executor is not None:
    await context.hook_executor.execute(
        HookEvent.POST_TOOL_USE,
        {
            "tool_name": tool_name,
            "tool_input": tool_input,          # the raw dict the model sent
            "tool_output": tool_result.content,
            "tool_is_error": tool_result.is_error,
            "event": "post_tool_use",
        },
    )
```

Those five keys are the complete input contract for extraction.

### 4.2 Hooks are configuration-driven only — there is no Python hook type

[`hooks/schemas.py`](../src/openharness/hooks/schemas.py) defines exactly four hook types:
`command`, `http`, `prompt`, `agent`. **There is no in-process Python callback hook.**

This is the single most important constraint on the design. We cannot register a Python
function. The capture path must be a `command` hook that shells out to a subprocess.

### 4.3 A command hook receives the payload two ways

[`hooks/executor.py`](../src/openharness/hooks/executor.py) — `_run_command_hook`:

```python
env={
    **os.environ,
    "OPENHARNESS_HOOK_EVENT": event.value,
    "OPENHARNESS_HOOK_PAYLOAD": json.dumps(payload),
}
```

plus `$ARGUMENTS` substring substitution (shell-escaped JSON) via `_inject_arguments`.

**We use the environment variable.** It avoids all quoting hazards and arbitrary length
limits on the command line.

### 4.4 Matching, ordering, and failure isolation

- `_matches_hook` runs `fnmatch` against `payload["tool_name"]`. One glob per hook
  definition, so a hook with no `matcher` sees every tool. We filter inside our script.
- `HookRegistry.get` sorts by `priority` descending; ties keep registration order.
- `block_on_failure: false` (the default for `command` hooks) means a non-zero exit is
  recorded but never interrupts the agent loop.

### 4.5 Memory directory resolution

[`memory/paths.py`](../src/openharness/memory/paths.py):

```python
def get_project_memory_dir(cwd: str | Path) -> Path:
    path = Path(cwd).resolve()
    digest = sha1(str(path).encode("utf-8")).hexdigest()[:12]
    memory_dir = get_data_dir() / "memory" / f"{path.name}-{digest}"
    memory_dir.mkdir(parents=True, exist_ok=True)
    return memory_dir
```

The graph file goes here, so it is per-project and colocated with `MEMORY.md`.
`get_data_dir()` honours the `OPENHARNESS_DATA_DIR` environment variable, which is how tests
will redirect it.

### 4.6 The concurrency pattern to copy

[`memory/manager.py`](../src/openharness/memory/manager.py) wraps every read-modify-write in
`exclusive_file_lock` and writes with `atomic_write_text`:

```python
from openharness.utils.file_lock import exclusive_file_lock   # ctx manager, takes a Path
from openharness.utils.fs import atomic_write_text            # (path, data, *, encoding, mode)

with exclusive_file_lock(memory_dir / ".kg.lock"):
    ...
    atomic_write_text(path, text)
```

This is mandatory, not optional — several tool calls can be in flight at once (subagents,
parallel tool use), and each spawns its own capture subprocess.

### 4.7 Slash command registration

[`commands/registry.py`](../src/openharness/commands/registry.py):

```python
@dataclass
class SlashCommand:
    name: str
    description: str
    handler: CommandHandler          # async (args: str, ctx: CommandContext) -> CommandResult
    remote_invocable: bool = True
    remote_admin_opt_in: bool = False
    aliases: tuple[str, ...] = ()

registry.register(SlashCommand("kg", "Query the project knowledge graph", _kg_handler))
```

`CommandContext` carries `cwd: str` and `tool_registry: ToolRegistry | None`, which is all we
need.

### 4.8 Tool registration

[`tools/base.py`](../src/openharness/tools/base.py) defines `BaseTool` with
`name` / `description` / `input_model` / `async execute(...) -> ToolResult` and an optional
`is_read_only`. Registration is one line appended to the tuple in
`create_default_tool_registry` in [`tools/__init__.py`](../src/openharness/tools/__init__.py).

### 4.9 Session-start prompt injection

[`prompts/context.py`](../src/openharness/prompts/context.py) — `build_runtime_system_prompt`:

```python
if include_project_memory and settings.memory.enabled:
    memory_section = load_memory_prompt(cwd, ...)
    if memory_section:
        sections.append(memory_section)
    ...
```

The graph summary is appended right after `memory_section`.

### 4.10 Measured import cost

`src/openharness/__init__.py` is **empty**, which is what makes the subprocess design viable.

| command | wall time (warm) |
| --- | --- |
| `python -c "import openharness"` | ~56 ms |
| `python -c "from openharness.memory.paths import get_project_memory_dir"` | ~120–220 ms |

The capture module must therefore import **stdlib + `openharness.config.paths` only**. No
pydantic, no typer, no httpx, no `openharness.memory`.

---

## 5. Architecture

```
    agent calls a tool
            │
            ▼
    engine/query.py   tool.execute(...)
            │
            ▼
    engine/query.py   hook_executor.execute(POST_TOOL_USE, payload)
            │
            ▼
    hooks/executor.py spawns:  python -m openharness.kg.capture
                               env OPENHARNESS_HOOK_PAYLOAD={...}
            │
            ▼
   ┌─────────────────────────────────────────────┐
   │  kg/capture.py        (stdlib-only imports) │
   │    1. read payload from env                 │
   │    2. kg/extract.py  → regex extraction     │
   │    3. kg/store.py    → lock, merge, atomic  │
   │       write, prune                          │
   │    4. exit 0, always                        │
   └─────────────────────────────────────────────┘
            │
            ▼
  <memory_dir>/knowledge_graph.json
            │
   ┌────────┴────────────┬───────────────────────┐
   ▼                     ▼                       ▼
 /kg <entity>       kg_query tool          prompts/context.py
 (human read)       (model read)           (session-start summary)
```

One write path, three read paths. The write path is fire-and-forget and can never break the
agent loop.

---

## 6. Data model

A single file, `knowledge_graph.json`, in the project memory directory.

```json
{
  "schema_version": 1,
  "updated_at": "2026-08-06T11:22:03Z",
  "stats": { "events_ingested": 412 },
  "recent_files": [
    "file:src/openharness/hooks/loader.py",
    "file:src/openharness/hooks/executor.py"
  ],
  "nodes": {
    "file:src/openharness/hooks/loader.py": {
      "id": "file:src/openharness/hooks/loader.py",
      "type": "file",
      "label": "src/openharness/hooks/loader.py",
      "count": 12,
      "first_seen": "2026-08-01T09:14:00Z",
      "last_seen": "2026-08-06T11:22:03Z",
      "attrs": { "tools": { "file_read": 8, "file_edit": 4 } }
    },
    "error:AssertionError": {
      "id": "error:AssertionError",
      "type": "error",
      "label": "AssertionError",
      "count": 4,
      "first_seen": "2026-07-14T16:02:11Z",
      "last_seen": "2026-08-06T11:22:03Z",
      "attrs": { "sample": "AssertionError: assert 'a' == 'b'" }
    },
    "function:HookRegistry": {
      "id": "function:HookRegistry",
      "type": "function",
      "label": "HookRegistry",
      "count": 3,
      "first_seen": "2026-08-01T09:14:00Z",
      "last_seen": "2026-08-06T11:22:03Z",
      "attrs": { "defined_in": ["src/openharness/hooks/loader.py"] }
    },
    "decision:hook-priority-sorts-descending": {
      "id": "decision:hook-priority-sorts-descending",
      "type": "decision",
      "label": "Hook priority sorts descending, ties keep registration order",
      "count": 1,
      "first_seen": "2026-07-20T10:00:00Z",
      "last_seen": "2026-07-20T10:00:00Z",
      "attrs": { "source_tool": "exit_plan_mode" }
    }
  },
  "edges": {
    "file:src/openharness/hooks/loader.py|co_occurs_with|file:src/openharness/hooks/executor.py": {
      "src": "file:src/openharness/hooks/loader.py",
      "rel": "co_occurs_with",
      "dst": "file:src/openharness/hooks/executor.py",
      "weight": 7,
      "last_seen": "2026-08-06T11:22:03Z"
    },
    "file:tests/test_hooks/test_priority.py|raised|error:AssertionError": {
      "src": "file:tests/test_hooks/test_priority.py",
      "rel": "raised",
      "dst": "error:AssertionError",
      "weight": 3,
      "last_seen": "2026-08-06T11:22:03Z"
    }
  }
}
```

### Design decisions worth defending

**Nodes and edges are dicts keyed by ID, not lists.** Merge is O(1), deduplication is free,
and the entire ingest reduces to "bump a counter, refresh a timestamp".

**`count` and `weight` are the ranking signal.** A file seen 40 times outranks one seen once.
This is what makes query output useful rather than noise.

**Node IDs are `type:label`.** Namespaced, so `file:foo` and `function:foo` never collide.

**Edge key is `src|rel|dst`.** Deterministic, so re-observing the same relation increments
rather than duplicating.

**`co_occurs_with` is stored canonically.** For symmetric relations, sort the two endpoint IDs
before building the key, so `A↔B` and `B↔A` land on the same entry.

### Node types — exactly four

| type | example label | source |
| --- | --- | --- |
| `file` | `src/openharness/hooks/loader.py` | `tool_input.file_path`, path regex over output |
| `function` | `HookRegistry` | `def` / `class` / `function` regexes over output |
| `error` | `AssertionError` | error-name regexes, pytest/tsc/rustc markers |
| `decision` | `Hook priority sorts descending…` | `exit_plan_mode` plan text, `todo_write` completions |

**Do not add a fifth type.** This is the scope guard.

### Edge types — five

| rel | direction | meaning |
| --- | --- | --- |
| `co_occurs_with` | file ↔ file (symmetric) | touched within the same recent window |
| `defines` | file → function | the function/class was seen defined in that file |
| `calls` | function → function | *stretch goal, optional* |
| `raised` | file → error | the error appeared in an event that also referenced the file |
| `relates_to` | decision → any | the decision mentioned or coincided with the node |

### Bounding growth

Cap at **5 000 nodes** and **20 000 edges**. On overflow, evict lowest `count` first, then
oldest `last_seen`. Roughly fifteen lines in `store.prune()`. Without this the JSON reaches
megabytes on a large repository and session-start loading becomes noticeable.

---

## 7. Extraction rules

All extraction lives in `kg/extract.py` as **pure functions over the payload dict**, using
`re` only. No I/O except a single `Path.exists()` check per candidate path.

### 7.1 Rule table

| Source | Rule | Produces |
| --- | --- | --- |
| `tool_input.file_path` / `.path` / `.notebook_path` | direct field read | `file:` node; weight `file_edit`/`file_write` higher than `file_read` |
| `tool_output` | `(?:^|[\s"'(\[])([\w./-]+/[\w.-]+\.(?:py\|pyi\|ts\|tsx\|js\|jsx\|go\|rs\|rb\|java\|md\|json\|toml\|ya?ml))` | `file:` nodes |
| `tool_output` (Python) | `^\s*(?:async\s+)?def\s+(\w+)` and `^\s*class\s+(\w+)` | `function:` nodes + `defines` edges |
| `tool_output` (TS/JS) | `(?:function\s+(\w+)\|(?:const\|let)\s+(\w+)\s*=\s*(?:async\s*)?\()` | `function:` nodes |
| `tool_output` | `\b([A-Z][A-Za-z0-9_]*(?:Error\|Exception\|Failure))\b` | `error:` nodes |
| `tool_output` | pytest `^E\s+(\w+(?:Error\|Exception))`; tsc/rustc `error(?:\[E\d+\])?:` | `error:` nodes (higher confidence) |
| `tool_is_error == true` | pair every file in the event with every error in the event | `raised` edges |
| files in a **narrow** event + `recent_files` ring buffer | pairwise | `co_occurs_with` edges |
| `tool_name == "todo_write"` with `checked: true` | the `item` text | `decision:` node |
| `tool_name == "bash"` running `git commit -m` | the commit subject line | `decision:` node |

> **As-built correction.** The plan assumed `exit_plan_mode` carried plan text. It does not:
> `ExitPlanModeToolInput` and `EnterPlanModeToolInput` are both empty models in this
> codebase, so neither can supply a decision. The two sources above are what actually exist.
> `relates_to` edges are drawn in `store._link_decisions` against the recent-file window,
> because a commit message or completed todo rarely names files itself.

> **As-built correction (found in real use, 2026-08-07/08).** The plan drew `co_occurs_with`
> between *every* file an event named, and let all of them into the recent-file window. Two
> separate explosions followed, and both needed fixing:
>
> 1. A single `bash` listing named 30 files and generated 435 edges — a graph with 446 of a
>    possible 465 edges, very nearly complete and carrying no information at all.
> 2. After capping event width, a later session *still* went complete (6 nodes, 15 edges),
>    because mentions were still entering `recent_files`. One incidental grep hit on
>    `app/auth.py` then linked to everything touched for the remainder of the session.
>
> `store._partition_files` and `store._link_co_occurrences` now treat the two kinds of file
> asymmetrically. Direct files link to each other and to the window, and persist in it.
> Mentions link *only* to the working set — never to each other — and never persist; above
> `MAX_CO_OCCURRENCE_FILES` (5) they are dropped entirely. Mentions are deliberately kept in
> narrow events because a failing test run names the test file only in its output, and that
> is the single most valuable link the graph draws. The sessions above now produce 4 and 3
> edges respectively, against 446 and 15.

### 7.2 Filters — where the feature lives or dies

Without these the graph fills with `node_modules/index.js` and `ValueError` mentioned inside
a docstring. A graph full of junk demos **worse** than no graph at all.

1. **Path deny-list** — reject any path containing `node_modules`, `.venv`, `venv`,
   `__pycache__`, `dist`, `build`, `.git`, `site-packages`, `.mypy_cache`, `.ruff_cache`.
2. **Existence check** — the path must exist relative to `cwd`. This single rule eliminates
   nearly all prose false positives such as `foo/bar.py` written in a comment.
3. **Output truncation** — truncate `tool_output` to 20 000 characters before applying any
   regex. Bounds worst-case latency deterministically.
4. **Tool skip-list** — `sleep`, `ask_user_question`, `todo_write` (except decisions),
   `kg_query` itself (never let the graph observe its own reads).
5. **Function-name stoplist** — drop names shorter than three characters and the set
   `{get, set, run, main, test, init, new, to, of}` unless the name also produced a
   `defines` edge.
6. **Error-name allow-shape** — must end in `Error`, `Exception`, or `Failure`, and must not
   be a known type name from the deny-list `{BaseException, Exception}` alone.

### 7.3 Output of extraction

```python
@dataclass(frozen=True)
class ExtractedBatch:
    nodes: list[Node]
    edges: list[Edge]
```

`extract_entities(payload: dict, cwd: Path, now: str) -> ExtractedBatch` is a pure function.
This is the most heavily unit-tested surface in the feature.

---

## 8. File-by-file specification

### 8.1 New package — `src/openharness/kg/`

#### `__init__.py` (~15 lines)

Re-exports the public surface, following the pattern of
[`memory/__init__.py`](../src/openharness/memory/__init__.py):

```python
"""Knowledge graph exports."""

from openharness.kg.query import format_query_result, query_graph
from openharness.kg.store import graph_path, ingest_event, load_graph, save_graph
from openharness.kg.summary import format_graph_summary

__all__ = [
    "format_graph_summary",
    "format_query_result",
    "graph_path",
    "ingest_event",
    "load_graph",
    "query_graph",
    "save_graph",
]
```

> Note: `capture.py` must **not** import this package `__init__`, because it would pull in
> the whole module graph. `capture.py` imports `openharness.kg.extract` and
> `openharness.kg.store` directly.

#### `types.py` (~60 lines)

Frozen dataclasses, stdlib only. No pydantic — this module is on the hot path.

```python
NodeType = Literal["file", "function", "error", "decision"]
EdgeRel  = Literal["co_occurs_with", "defines", "calls", "raised", "relates_to"]

@dataclass(frozen=True)
class Node:
    id: str
    type: NodeType
    label: str
    count: int = 1
    first_seen: str = ""
    last_seen: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Edge:
    src: str
    rel: EdgeRel
    dst: str
    weight: int = 1
    last_seen: str = ""

    @property
    def key(self) -> str:
        return f"{self.src}|{self.rel}|{self.dst}"

@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[str, Edge] = field(default_factory=dict)
    recent_files: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    updated_at: str = ""
```

Plus `to_dict` / `from_dict` helpers and `SCHEMA_VERSION = 1`.

#### `extract.py` (~180 lines)

Compiled module-level regexes, the filter constants from §7.2, and:

```python
def extract_entities(payload: dict[str, Any], cwd: Path, now: str) -> ExtractedBatch: ...
def _extract_files(payload, cwd) -> list[str]: ...
def _extract_functions(text, file_hint) -> list[tuple[str, str | None]]: ...
def _extract_errors(text, is_error) -> list[tuple[str, str]]: ...
def _extract_decision(payload) -> tuple[str, str] | None: ...
def _is_interesting_path(raw: str, cwd: Path) -> bool: ...
```

**Zero openharness imports.** Fully testable with dicts and a `tmp_path`.

#### `store.py` (~200 lines)

```python
GRAPH_FILENAME = "knowledge_graph.json"
LOCK_FILENAME  = ".kg.lock"
MAX_NODES = 5_000
MAX_EDGES = 20_000
RECENT_FILES_WINDOW = 10

def graph_path(cwd: str | Path) -> Path: ...
def load_graph(cwd) -> Graph:            # corrupt/missing file → empty Graph, never raises
def save_graph(cwd, graph: Graph) -> None:
def merge_batch(graph: Graph, batch: ExtractedBatch, now: str) -> Graph:
def ingest_event(cwd, payload: dict, *, now: str | None = None) -> Graph:
def prune(graph: Graph) -> Graph:
```

`ingest_event` holds `exclusive_file_lock` across load → merge → prune → `atomic_write_text`.
Only `openharness.config.paths`, `openharness.utils.file_lock`, and `openharness.utils.fs`
are imported.

> The `get_project_memory_dir` logic is re-derived locally (six lines: `sha1` of the resolved
> path, first 12 hex chars) rather than imported from `openharness.memory.paths`, to keep the
> hot-path import graph minimal. Add a comment cross-referencing `memory/paths.py` so the two
> stay in sync, and a test asserting they produce identical directories.

#### `query.py` (~140 lines)

```python
@dataclass(frozen=True)
class QueryResult:
    node: Node | None
    incoming: dict[str, list[tuple[Node, int]]]   # rel -> [(node, weight)]
    outgoing: dict[str, list[tuple[Node, int]]]
    second_hop: list[tuple[Node, int]]
    suggestions: list[str]                        # populated when node is None

def resolve_entity(graph: Graph, entity: str) -> Node | None: ...
def query_graph(graph: Graph, entity: str, *, depth: int = 1, limit: int = 20) -> QueryResult: ...
def format_query_result(result: QueryResult, *, entity: str) -> str: ...
```

Resolution ladder: exact ID → exact label → case-insensitive substring →
`difflib.get_close_matches`. On a miss, return the top nodes by `count` as suggestions.

#### `capture.py` (~70 lines)

```python
"""PostToolUse hook entry point. Invoked as: python -m openharness.kg.capture"""

import json, os, sys
from pathlib import Path

def main() -> int:
    raw = os.environ.get("OPENHARNESS_HOOK_PAYLOAD")
    if not raw:
        return 0
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return 0
    if not isinstance(payload, dict):
        return 0
    try:
        from openharness.kg.store import ingest_event
        ingest_event(Path.cwd(), payload)
    except Exception:                      # noqa: BLE001 — never break the agent loop
        if os.environ.get("OPENHARNESS_KG_DEBUG"):
            import traceback; traceback.print_exc(file=sys.stderr)
        return 0
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

The blanket `except Exception` is deliberate and the comment must say so: a regex bug in
extraction must never surface as a hook failure in the user's session. `OPENHARNESS_KG_DEBUG`
provides the escape hatch for development.

#### `summary.py` (~50 lines)

```python
def format_graph_summary(cwd, *, top_n: int = 8, max_chars: int = 1200) -> str | None: ...
```

Returns `None` when the graph is empty, so the section is simply omitted. Renders the
`# Knowledge Graph` block shown in §10.

### 8.2 New tool — `src/openharness/tools/kg_query_tool.py` (~90 lines)

```python
class KnowledgeGraphQueryInput(BaseModel):
    entity: str = Field(description="File path, function name, error type, or decision to look up.")
    depth: int  = Field(default=1, ge=1, le=2, description="Neighbour hops to traverse.")
    limit: int  = Field(default=20, ge=1, le=100, description="Max related nodes per relation.")

class KnowledgeGraphQueryTool(BaseTool):
    name = "kg_query"
    description = (
        "Query the project knowledge graph for entities related to a file, function, error, "
        "or decision. The graph is built automatically from prior tool activity and records "
        "which files change together, which functions live where, and which files are "
        "implicated in which errors. Read-only; no model calls."
    )
    input_model = KnowledgeGraphQueryInput

    def is_read_only(self, arguments): return True

    async def execute(self, arguments, context) -> ToolResult:
        graph = load_graph(context.cwd)
        result = query_graph(graph, arguments.entity, depth=arguments.depth, limit=arguments.limit)
        return ToolResult(
            output=format_query_result(result, entity=arguments.entity),
            metadata={"node": ..., "related": [...], "graph_size": len(graph.nodes)},
        )
```

Mirrors the `metadata` convention already used by `CodeHotspotsTool`.

### 8.3 Modified files — four small edits

| File | Edit |
| --- | --- |
| [`tools/__init__.py`](../src/openharness/tools/__init__.py) | one import line, one entry appended to the tuple in `create_default_tool_registry` |
| [`commands/registry.py`](../src/openharness/commands/registry.py) | add `_kg_handler` and `registry.register(SlashCommand("kg", ...))` near the other feature commands |
| [`prompts/context.py`](../src/openharness/prompts/context.py) | after `sections.append(memory_section)`, append `format_graph_summary(cwd)` when non-empty and `settings.memory.enabled` |
| `README.md` | one short section pointing at this document |

Sketch of the command handler, following the shape of the existing handlers:

```python
async def _kg_handler(args: str, context: CommandContext) -> CommandResult:
    from openharness.kg import format_query_result, load_graph, query_graph

    cwd = Path(context.cwd).expanduser().resolve()
    tokens = args.split(maxsplit=1)
    if not tokens:
        return CommandResult(message=_kg_usage(cwd))
    action, rest = tokens[0], (tokens[1] if len(tokens) > 1 else "")

    if action == "stats":  return _kg_stats(cwd)
    if action == "init":   return _kg_init(cwd)        # writes the hook into settings.json
    if action == "prune":  return _kg_prune(cwd)
    if action == "reset":  return _kg_reset(cwd, rest) # requires "--yes"

    graph = load_graph(cwd)
    result = query_graph(graph, args.strip())
    return CommandResult(message=format_query_result(result, entity=args.strip()))
```

---

## 9. Configuration

The hook the user adds to `settings.json` (project or user scope). `settings.hooks` is typed
`dict[str, list[HookDefinition]]`, so this validates against `CommandHookDefinition`:

```json
{
  "hooks": {
    "post_tool_use": [
      {
        "type": "command",
        "command": "python -m openharness.kg.capture",
        "timeout_seconds": 5,
        "block_on_failure": false,
        "priority": -10
      }
    ]
  }
}
```

- `block_on_failure: false` is **non-negotiable** — a bug in extraction must never break the
  agent loop.
- `priority: -10` runs it after any user-defined hooks that might block.
- No `matcher`, so it observes every tool; filtering happens in `extract.py`, where it can be
  tested.

`/kg init` writes exactly this block (merging, not overwriting, any existing
`post_tool_use` list) so the demo is a one-command setup.

---

## 10. Worked end-to-end example

### Turn 1 — the agent reads a file

`file_read` on `src/openharness/hooks/loader.py`. The hook fires with:

```json
{"tool_name": "file_read",
 "tool_input": {"file_path": "src/openharness/hooks/loader.py"},
 "tool_output": "class HookRegistry:\n    def register(self, event, hook):\n        ...\n    def get(self, event):\n        ...",
 "tool_is_error": false,
 "event": "post_tool_use"}
```

Extraction yields:

```
nodes  file:src/openharness/hooks/loader.py   (attrs.tools.file_read = 1)
       function:HookRegistry
       function:register
edges  file:.../loader.py --defines--> function:HookRegistry
       file:.../loader.py --defines--> function:register
```

`get` is dropped by the function stoplist. `recent_files` becomes `[loader.py]`.
Elapsed: roughly 90 ms in a subprocess; the agent never waits.

### Turn 2 — the agent edits the same file

`file_edit` → `file:.../loader.py` count 1 → 2, `attrs.tools.file_edit = 1`. No new nodes.

### Turn 3 — the agent runs the tests and they fail

```json
{"tool_name": "bash",
 "tool_input": {"command": "pytest tests/test_hooks/ -q"},
 "tool_output": "tests/test_hooks/test_priority.py::test_order FAILED\nE   AssertionError: assert 'a' == 'b'\n1 failed",
 "tool_is_error": true}
```

Extraction:

- path regex → `tests/test_hooks/test_priority.py` — exists on disk ✓, not in a deny-listed
  directory ✓ → `file:` node
- pytest marker `^E\s+(\w+Error)` → `error:AssertionError` (high confidence)
- `tool_is_error == true` → `raised` edge from each file in the event to each error
- co-occurrence against `recent_files` → `test_priority.py ↔ loader.py`

```
edges  file:tests/test_hooks/test_priority.py --raised-->         error:AssertionError   w=1
       file:tests/test_hooks/test_priority.py --co_occurs_with--> file:.../loader.py     w=1
```

### Three weeks later — a fresh session starts

`build_runtime_system_prompt` injects:

```
# Knowledge Graph
412 events · 137 nodes · 291 edges · updated 2026-08-06
Hottest files: hooks/loader.py (12) · engine/query.py (9) · hooks/executor.py (8)
Recurring errors: AssertionError (4) · TimeoutError (2)
Query it with the kg_query tool, or /kg <entity>.
```

This paragraph is the difference between a feature that gets used and one that sits unused —
without it the model has no reason to ever call `kg_query`.

### The payoff query

```
> /kg AssertionError
```

```
error:AssertionError                       seen 4x · first 2026-07-14 · last 2026-08-06
  sample: AssertionError: assert 'a' == 'b'

  ← raised in
      tests/test_hooks/test_priority.py                     3x
      tests/test_commands/test_registry.py                  1x

  ↔ two hops — files co-occurring with those
      src/openharness/hooks/loader.py                       7x
      src/openharness/hooks/executor.py                     4x

  → related decisions
      "Hook priority sorts descending, ties keep order"     2026-07-20
```

Nobody ever wrote down *"AssertionError in test_priority.py usually follows an edit to
loader.py"*. It fell out of counting co-occurrences.

### The file-centric query

```
> /kg loader.py
```

```
file:src/openharness/hooks/loader.py       seen 12x (read 8 · edit 4) · last 2026-08-06

  → defines
      HookRegistry · register · load_hook_registry

  ↔ co-occurs with
      src/openharness/hooks/executor.py                     7x
      src/openharness/hooks/schemas.py                      5x
      tests/test_hooks/test_priority.py                     3x

  → implicated in errors
      AssertionError                                        4x
```

Read as: *"if I touch loader.py I should look at executor.py and schemas.py, and
test_priority.py will probably break."* That is a genuinely useful briefing to hand an agent
before it starts editing.

---

## 11. Query semantics and output format

`/kg <entity>` and the `kg_query` tool share one implementation.

1. **Resolve** — exact ID → exact label → case-insensitive substring →
   `difflib.get_close_matches(n=5, cutoff=0.6)`. Zero matches returns
   `"No match for 'x'. Did you mean: …"` plus the five highest-`count` nodes. Multiple strong
   matches are listed for disambiguation.
2. **Walk** — collect every edge where the node is `src` or `dst` (hop 1). When `depth == 2`,
   expand once more from the top five hop-1 neighbours only, capped hard.
3. **Rank** — sort by `weight` descending, then `last_seen` descending. Cap at `limit` per
   relation group.
4. **Format** — group by relation with direction arrows (`←` incoming, `→` outgoing,
   `↔` symmetric) and counts, as shown above.

### Subcommand surface

Following the multi-verb style of `/memory`:

| command | behaviour |
| --- | --- |
| `/kg <entity>` | query |
| `/kg stats` | node/edge counts, top nodes, file size, last update |
| `/kg init` | merge the capture hook into `settings.json` |
| `/kg prune` | force eviction pass |
| `/kg reset --yes` | delete the graph file |
| `/kg` (bare) | usage plus the graph path |

---

## 12. Test plan

New directory `tests/test_kg/`, following the conventions in `tests/test_tools/`.

All tests set `OPENHARNESS_DATA_DIR` to a `tmp_path` via `monkeypatch` so nothing touches the
real memory directory.

### `test_extract.py` — highest value; extraction is where the bugs are

Table-driven: payload in, expected nodes/edges out.

- pytest failure output → the right error and file
- `tsc` output → error node
- a Python file body → `defines` edges and correct function names
- a TypeScript file body → function nodes
- a path inside `node_modules` → **rejected**
- a path that does not exist on disk → **rejected**
- a 50 KB output → truncated, and runtime stays bounded
- `tool_is_error: true` with two files and one error → two `raised` edges
- stoplisted function names → dropped
- `exit_plan_mode` payload → one `decision` node

### `test_store.py`

- merging the same event twice bumps `count` to 2 rather than creating a duplicate
- corrupt JSON on disk → `load_graph` returns an empty graph and does not raise
- missing file → empty graph
- `prune` respects `MAX_NODES` / `MAX_EDGES` and evicts lowest `count` first
- `co_occurs_with` is canonicalised: ingesting A-then-B and B-then-A produce **one** edge
- `graph_path(cwd)` equals `get_project_memory_dir(cwd) / "knowledge_graph.json"`
  *(guards the deliberate duplication noted in §8.1)*
- a concurrency smoke test: N threads calling `ingest_event`, final `events_ingested == N`

### `test_query.py`

- exact / substring / fuzzy resolution
- no match → suggestions are populated and the message is graceful
- ranking is by weight then recency
- `depth=2` respects the cap
- `format_query_result` on an empty graph does not crash

### `test_capture.py`

- set `OPENHARNESS_HOOK_PAYLOAD`, call `main()`, assert the graph file exists with the right
  nodes
- malformed JSON → returns 0, writes nothing, prints no traceback
- missing env var → returns 0
- an extraction exception (monkeypatched) → still returns 0

### `test_integration.py`

Build a real `HookRegistry` + `HookExecutor` with a `CommandHookDefinition` pointing at
`python -m openharness.kg.capture`, execute `HookEvent.POST_TOOL_USE` with a realistic
payload, and assert the graph file materialises. Setup copied from
[`tests/test_hooks/test_executor.py`](../tests/test_hooks/test_executor.py).

### `tests/test_tools/test_kg_query_tool.py`

- the tool appears in `create_default_tool_registry()`
- `is_read_only` is `True`
- querying an empty graph returns a helpful message, not an error
- `metadata` carries the structured result

---

## 13. Build order

Ordered so there is something demonstrable after almost every step.

| # | Step | Estimate | Demoable? |
| --- | --- | --- | --- |
| 1 | `types.py` + `store.py` (load / save / merge / lock / prune) | 45 min | no |
| 2 | `extract.py` + `test_extract.py` | 75 min | yes — parse real pytest output |
| 3 | `capture.py`, driven manually via `OPENHARNESS_HOOK_PAYLOAD=… python -m openharness.kg.capture` | 30 min | yes — JSON file appears |
| 4 | Wire the real hook into `settings.json`, run a live session, inspect the JSON | 30 min | **yes — the "it fills itself" moment** |
| 5 | `query.py` + `format_query_result` | 60 min | no |
| 6 | `/kg` slash command | 30 min | **yes — the headline demo** |
| 7 | `kg_query` tool + registration | 30 min | yes — the model uses it unprompted |
| 8 | `summary.py` + `prompts/context.py` injection | 30 min | yes — closes the loop |
| 9 | Remaining tests, `/kg init`, docs, prune tuning | 90 min | ship |

Roughly seven hours. Steps 1–6 (~4.5 h) form a complete, honest demo on their own; steps 7–8
are what make it read as a platform feature rather than a script.

---

## 14. Performance budget

Measured on an M-series Mac, CPython 3.12, capturing a 39 000-character `file_read` of
`src/openharness/engine/query.py`:

| Item | Budget | Measured | How it is enforced |
| --- | --- | --- | --- |
| Capture subprocess wall time | < 150 ms | **120 ms** (5 runs, ±5 ms) | stdlib-only imports on the hot path |
| — of which `import kg.store` | — | **87 ms** | interpreter startup + `config.paths` + `utils.*` only |
| — of which extract + merge + write | < 15 ms | **3.6 ms** median (max 6.2) | output truncated to 20 000 chars; regexes precompiled |
| Lock hold time | < 10 ms | ≈ 3.6 ms | critical section is load → merge → prune → write, nothing else |
| Graph file size | < 2 MB | 17 KB at 28 nodes | `MAX_NODES` / `MAX_EDGES` caps with eviction |
| Session-start summary | < 1 200 chars | enforced | `format_graph_summary(max_chars=1200)` |
| Impact on agent turn latency | ≈ 0 | ≈ 0 | subprocess runs concurrently with the next step; `block_on_failure: false` |

The headline number to quote is that **97% of the 120 ms is Python interpreter startup**,
not the feature. The actual graph work is under 4 ms.

To re-measure:

```bash
OPENHARNESS_HOOK_PAYLOAD='{"tool_name":"file_read","tool_input":{"file_path":"README.md"},"tool_output":"","tool_is_error":false}' \
  /usr/bin/time -p python -m openharness.kg.capture
```

---

## 15. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| **Subprocess spawned on every tool call.** | Keep `capture.py`'s import graph to stdlib plus `config.paths` / `utils.*`. Measured at ~90 ms, running concurrently with the agent. Instrument it and publish the number. |
| **Lock contention** with parallel tool calls or subagents. | `exclusive_file_lock` with a short critical section. If contention shows up, fall back to an append-only `kg_events.jsonl` with lazy compaction on read — design `store.py` so that swap touches one function. |
| **Garbage nodes — the real failure mode.** | The §7.2 filters are mandatory, especially the `Path.exists()` check. Budget time after step 4 to eyeball the graph and tighten regexes. A junk-filled graph demos worse than no graph. |
| **`raised` edges are correlational, not causal.** | Never claim causation in the output. Label relations "implicated in" and "co-occurs with". Intellectually honest *and* exactly what the data supports. |
| **"Why not just use an LLM for extraction?"** | Because rule-based is free, deterministic, offline, unit-testable, and runs on every tool call without spending a token. Here it is the correct engineering choice, not a shortcut — say so directly. |
| **Duplicated memory-dir logic** between `kg/store.py` and `memory/paths.py`. | A dedicated test asserts the two produce identical paths, plus a cross-reference comment in both files. |
| **No model credit available for live runs.** | Steps 1–6 require **zero** model calls. Step 7 is verifiable structurally (the tool appears in `registry.to_api_schema()`), step 8 likewise (the section appears in `build_runtime_system_prompt()` output). Build the demo around `/kg`, not around the model choosing to call `kg_query`. |

---

## 16. Explicit non-goals

Stating these up front prevents scope creep and pre-empts the obvious review questions.

- **No graph database.** One JSON file. If it outgrows that, the problem has changed.
- **No embeddings or semantic similarity.** Resolution is exact → substring → `difflib`.
- **No LLM extraction.** Rules only. Determinism and zero cost are the point.
- **No fifth node type.** `file`, `function`, `error`, `decision`. That is the contract.
- **No cross-project graph.** Per-project, keyed the same way `MEMORY.md` is.
- **No replacement of `MEMORY.md`.** The graph is additive; the flat store keeps working
  untouched, and nothing in the existing memory subsystem changes behaviour.
- **No write path from the model.** The model reads the graph; only the hook writes it. This
  keeps the store trustworthy and keeps token cost at zero.

---

## 17. Demo script

Roughly three minutes.

1. `cat knowledge_graph.json` → **"file not found."** Establish the empty start.
2. Show the eight-line hook config. *"That is the entire integration."*
3. Run a real session: read two files, edit one, run a failing test.
4. `jq '.stats, (.nodes|length), (.edges|length)' knowledge_graph.json` →
   **"it filled itself, and it spent zero tokens."**
5. `/kg AssertionError` → the neighbour block.
6. Point at the co-occurrence line: **"nothing wrote this down; it emerged from counting."**
7. Start a fresh session, run `/context`, show the Knowledge Graph section inside the system
   prompt. *"The next agent starts already knowing."*

---

## Appendix — deviations from the original brief

**1. Extraction reads `tool_input` as well as `tool_output`.** The brief specifies extraction
from *ToolResult output*. In practice roughly half the usable signal is in `tool_input`:
`file_path` on every read / edit / write is a clean, essentially false-positive-free file
node, whereas output regexes are inherently noisy. The implementation uses both. Same effort,
materially better graph.

**2. Decision sources changed.** The plan assumed `exit_plan_mode` carried plan text; it takes
no arguments in this codebase. Decisions come from completed `todo_write` items and
`git commit -m` subjects instead. See §7.1.

**3. `raised` edges are only drawn when the tool actually failed.** An earlier draft drew them
whenever an error name appeared alongside a file. That fires on `except ValueError:` in source
code being read, which is noise. The implementation gates on `tool_is_error`, verified by
`test_raised_edges_only_on_failure`.

**4. `UP017` is intentionally not satisfied.** Ruff suggests `datetime.UTC` in `kg/store.py`,
which requires Python 3.11, but `requires-python` is `>=3.10`. `timezone.utc` is used instead,
matching `memory/schema.py`. This is the one lint finding left open in the new files.
