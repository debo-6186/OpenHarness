# `openharness.kg` — knowledge graph memory

A self-populating graph of the entities an agent touches: **files**, **functions**,
**errors**, and **decisions**, plus the relations between them.

It sits beside the flat `MEMORY.md` store and answers a question that store cannot:
*what is related to this thing?* Flat memory holds prose, and nothing inside a paragraph is
connected to anything else. This module stores connections explicitly, so they can be
traversed and counted.

Extraction is rule-based — regexes and a dict merge. **No model calls, no tokens, no network.**

---

## Quick start

```bash
/kg init             # register the capture hook in settings.json
                     # restart the session, then use the agent normally
/kg stats            # confirm it is filling
/kg list             # every stored entity, most-observed first
/kg list error       # just the errors, with their sample lines
/kg loader.py        # query one entity and its neighbours
```

The model reaches the same data through the `kg_query` tool. It is told the graph exists via
a summary injected into the system prompt at session start — without that, it would never
think to ask.

The graph is inert until `/kg init` runs. Nothing changes behaviour before then.

---

## What it produces

After a read, an edit, and a failing test run:

```
> /kg AssertionError

error:AssertionError        seen 2x · last 2026-08-06
  sample: E   AssertionError: assert 4 == 5

  ← raised in
      tests/test_hooks/test_priority.py                    2x

  ↔ two hops out
      src/openharness/hooks/loader.py                      3x
      fix(hooks): sort registry by priority descending     1x
```

No single event recorded "AssertionError in test_priority.py usually follows an edit to
loader.py". It emerges from counting co-occurrences across events. That is the point of the
module: surfacing facts nobody wrote down.

---

## How it works

```
agent calls a tool
        │
        ▼
engine/query.py ─── hook_executor.execute(POST_TOOL_USE, payload)
        │
        ▼
hooks/executor.py ─ spawns: python -m openharness.kg.capture
                    env OPENHARNESS_HOOK_PAYLOAD={...}
        │
        ▼
  capture.py → extract.py → store.py
        │
        ▼
<project memory dir>/knowledge_graph.json
        │
   ┌────┴─────────────┬──────────────────────┐
   ▼                  ▼                      ▼
/kg <entity>     kg_query tool         prompts/context.py
  (human)          (model)             (session-start summary)
```

One write path, three read paths.

### Why a subprocess

`hooks/schemas.py` defines four hook types — `command`, `http`, `prompt`, `agent`. **There is
no in-process Python hook type**, so a Python callback cannot be registered. Capture therefore
shells out, receiving the payload as JSON in `OPENHARNESS_HOOK_PAYLOAD`.

This is the constraint that shapes the whole module, and it is why `capture.py`, `extract.py`,
`types.py` and `store.py` import nothing heavier than `config.paths` and `utils.*`. Pulling in
the wider package would put real latency on a path that runs after every tool call.

For the same reason `store.project_memory_dir` deliberately duplicates
`memory.paths.get_project_memory_dir` (six lines of `sha1`) rather than importing it, which
costs 120–220 ms. `test_store.py::test_graph_path_matches_memory_dir` fails if the two drift.

---

## Module map

| Module | Role | Imports |
|---|---|---|
| `types.py` | `Node`, `Edge`, `Graph`, `ExtractedBatch`; tolerant JSON round-trip | stdlib only |
| `extract.py` | Rules: payload → nodes and edges | stdlib + `types` |
| `store.py` | Load, merge, prune, atomic write, all under a file lock | + `config.paths`, `utils.*` |
| `query.py` | Resolve → walk → rank → format | + `types` |
| `capture.py` | Hook entry point; always exits 0 | lazy-imports `store` |
| `summary.py` | Session-start prompt section | + `store` |

`capture.py` does **not** import this package's `__init__`, which would pull in everything.

Outside this package: `tools/kg_query_tool.py`, the `/kg` handlers in `commands/registry.py`,
and four lines in `prompts/context.py`.

---

## Data model

One JSON file in the project memory directory, next to `MEMORY.md`.

```json
{
  "schema_version": 1,
  "updated_at": "2026-08-06T14:50:50Z",
  "stats": { "events_ingested": 412 },
  "recent_files": ["file:src/hooks/loader.py"],
  "nodes": {
    "file:src/hooks/loader.py": {
      "id": "file:src/hooks/loader.py", "type": "file", "label": "src/hooks/loader.py",
      "count": 12, "first_seen": "...", "last_seen": "...",
      "attrs": { "tools": { "file_read": 8, "file_edit": 4 } }
    }
  },
  "edges": {
    "file:src/hooks/loader.py|co_occurs_with|file:src/hooks/executor.py": {
      "src": "...", "rel": "co_occurs_with", "dst": "...", "weight": 7, "last_seen": "..."
    }
  }
}
```

**Node types — exactly four.** `file`, `function`, `error`, `decision`.

**Edge relations — five.** `co_occurs_with` (symmetric), `defines`, `calls`, `raised`,
`relates_to`.

Design notes:

- Nodes and edges are **dicts keyed by ID**, not lists. Merge is O(1) and dedup is free.
- `count` and `weight` are the ranking signal, and the reason query output is useful rather
  than noise. A file seen 40 times outranks one seen once.
- Node IDs are `type:label`, so `file:foo` and `function:foo` never collide.
- Symmetric edges sort their endpoints before keying, so `A↔B` and `B↔A` are one entry.
- Malformed records are **dropped, not raised on**. A corrupt store degrades to a smaller
  graph, never to a broken session.
- Growth is capped at 5 000 nodes / 20 000 edges, evicting lowest `count` then oldest.

---

## Extraction rules

| Source | Produces |
|---|---|
| `tool_input.file_path` / `.path` / `.notebook_path` | `file` node, with the tool recorded in `attrs.tools` |
| Paths in `tool_output` of a **narrow** search/listing call | `file` nodes, recorded in `attrs.mentions` |
| `def` / `class` / `function` / `fn` / `func` in output | `function` nodes + `defines` edges |
| Pytest `E   XError`, tracebacks, `error TS1234`, `error[E0433]` | `error` nodes with a sample line |
| `tool_is_error` **and** files present | `raised` edges |
| Files in a *narrow* event, plus the recent-file window | `co_occurs_with` edges |
| `todo_write` with `checked: true`; `git commit -m` subjects | `decision` nodes |

`exit_plan_mode` and `enter_plan_mode` take no arguments in this codebase, so neither can
supply plan text — hence the two decision sources above.

### Precision filters

A graph full of junk is worse than no graph, so candidates are rejected when they are:

- inside `node_modules`, `.venv`, `__pycache__`, `dist`, `build`, `site-packages`, …
- an unrecognised extension, or a directory
- outside `cwd`
- **not present on disk** — the single highest-value rule; it stops prose like
  "see `foo/bar.py`" from ever becoming a node
- a generic function name (`get`, `run`, `main`, …), a dunder, or under three characters
- bare `Exception` / `BaseException`
- **a path inside file *content*** — see below

`raised` edges are drawn **only when the tool actually failed**, so reading an
`except ValueError:` clause is not mistaken for a failure. Output is truncated to 20 000
characters before any regex runs, which bounds worst-case latency.

### Where a path appeared decides whether it counts

Two rules, both learned from false positives in real use.

**1. Content is not a file listing.** Output paths are extracted only from **search and
listing** tools (`grep`, `glob`, `bash`). For content-bearing tools — `read_file`,
`write_file`, `edit_file`, `notebook_edit`, listed in `extract.CONTENT_TOOLS` — output paths
are ignored entirely. The same rule drops exception names from *successful* content tools: a
`raise ValueError(...)` in source is code, not a failure that happened.

**2. Navigation is not work.** Any event naming more than `MAX_MENTIONED_FILES` (5) files
records none of them. `find . -name '*.py' | head -50` enumerates the repo; it says nothing
about the task. In real use it produced **31 file nodes from 8 events**, burying the three
files actually read under entries like `web/app.js`. That session now yields 3 file nodes.

Note this drops the *nodes*, not merely their edges — a node nobody touched still pollutes
`/kg stats`, `/kg list`, and the session-start summary the model reads.

A path inside file content is a reference in code or prose, not a file the agent worked with.
The example that motivated rule 1: reading `core/config.py` created a node for `app/auth.py`,
purely because of the comment

```python
# invalidate every open session (see app/auth.py); generated on first login.
```

`app/auth.py` is a real file, so the existence check cannot reject it — the disqualifying fact
is *where* the path appeared. The file a content tool acted on is already captured from
`tool_input`, so nothing is lost.

This does not affect failing-test output: `bash` is a search-class tool, so
`tests/test_x.py::test_y FAILED` still yields both the file node and the `raised` edge.

### How co-occurrence is gated

`co_occurs_with` is the one relation that can explode combinatorially, so direct files and
mentions are treated asymmetrically — see `store._partition_files` and
`store._link_co_occurrences`:

| | Links to | Enters `recent_files`? |
|---|---|---|
| **Direct** (`tool_input.file_path`) | other direct files, and the recent-file window | yes |
| **Mention** (matched in output) | the working set only — *never* other mentions | **no** |
| **Mention in a wide event** (> `MAX_CO_OCCURRENCE_FILES`, default 5) | nothing | no |

The asymmetry is the whole point. A file named in output is interesting insofar as it relates
to *what you were doing when it appeared*. Two unrelated grep hits are not related to each
other, and an incidental hit must not join the persistent working set.

Both halves of this were learned from real use, not theory:

- A single `bash` listing named 30 files and generated **435 edges**, producing a graph with
  446 of a possible 465 — very nearly complete, and therefore meaningless.
- After capping event width, a subsequent session still went complete (6 nodes, 15 edges)
  because mentions were still entering `recent_files`. One grep hit on `app/auth.py` then
  linked to everything touched for the rest of the session. That session now yields **3
  edges** — exactly the three files actually read.

Mentions still become nodes throughout. A file that keeps turning up in searches is worth
recording; it just does not get to claim relationships.

---

## Performance

Measured on an M-series Mac, CPython 3.12, capturing a 39 000-character `file_read`:

| | Budget | Measured |
|---|---|---|
| Capture subprocess, wall clock | < 150 ms | **120 ms** (5 runs, ±5 ms) |
| — interpreter startup + imports | — | 87 ms |
| — extract + merge + prune + write | < 15 ms | **3.6 ms** median (max 6.2) |
| Graph file size | < 2 MB | 17 KB at 28 nodes |

97% of the cost is Python startup, not this module. The subprocess runs concurrently with the
agent's next step, so the effect on turn latency is approximately zero.

Re-measure with:

```bash
OPENHARNESS_HOOK_PAYLOAD='{"tool_name":"file_read","tool_input":{"file_path":"README.md"},"tool_output":"","tool_is_error":false}' \
  /usr/bin/time -p python -m openharness.kg.capture
```

---

## Failure policy

`capture.main()` catches **every** exception and always exits 0, and the hook is registered
with `block_on_failure: false`. A regex bug, a full disk, or a lock timeout must degrade to
"no graph update" — never to a broken agent turn.

While developing, set `OPENHARNESS_KG_DEBUG=1` to print tracebacks to stderr instead of
swallowing them silently.

---

## Extending it

**A new extraction rule** — add a compiled pattern and a branch in
`extract.extract_entities`, then a case in `tests/test_kg/test_extract.py`. Keep the function
pure; it takes a dict and returns an `ExtractedBatch`.

**A new node type** — add it to `NODE_TYPES` in `types.py`, emit it from `extract.py`, and
give it a label in `query._OUTGOING_LABELS` / `_INCOMING_LABELS`. Think hard first: four types
is a deliberate scope guard, and every addition dilutes ranking.

**A new relation** — add to `EDGE_RELS`, and to `SYMMETRIC_RELS` if direction is meaningless.

**Changing the stored shape** — bump `SCHEMA_VERSION`. `Graph.from_dict` discards graphs
whose version it does not recognise, so old stores are dropped rather than misread.

---

## Tests

```bash
pytest tests/test_kg tests/test_tools/test_kg_query_tool.py -q     # 118 tests
```

| File | Tests | Focus |
|---|---|---|
| `test_extract.py` | 38 | Rejection cases, per-language definitions, error formats, truncation, malformed payloads |
| `test_store.py` | 28 | Merge semantics, corrupt-file recovery, symmetric dedup, co-occurrence gating, prune order, 24-way concurrent ingest |
| `test_query.py` | 17 | Resolution ladder, ranking, second hop, empty-graph rendering |
| `test_command.py` | 17 | `/kg` subcommands, including hook registration idempotence |
| `test_capture.py` | 7 | Every failure mode still exits 0 |
| `test_kg_query_tool.py` | 7 | Registration, read-only flag, schema, metadata |
| `test_integration.py` | 4 | End to end through the real `HookExecutor` |

Tests redirect storage with `OPENHARNESS_DATA_DIR`, so none touch a real memory directory.

---

## Testing rationale

The distribution above is deliberate, not incidental. Each layer exists because a *different*
kind of failure is possible there, and the effort is weighted toward the failures that are
silent, permanent, or user-visible.

### `test_extract.py` (29) — the only gatekeeper

Extraction is the sole place that decides what enters the graph. Every other module faithfully
processes whatever it is handed. That asymmetry matters: a **missed** entity is recovered on
the next tool call, but a **junk** entity persists forever and dilutes the ranking of every
future query. Precision is worth far more than recall here.

So roughly half this file tests *rejection*, not extraction:

- `test_nonexistent_paths_are_rejected` — prose like "see `docs/imaginary/thing.py`" must not
  become a node. This is the single highest-value rule in the module, and this is its test.
- `test_vendored_paths_are_rejected`, `test_unknown_extensions_are_rejected`,
  `test_paths_outside_cwd_are_rejected`, `test_directories_are_rejected` — the deny-list.
- `test_raised_edges_only_on_failure` — reading an `except ValueError:` clause in source must
  not be recorded as a failure. An earlier draft got this wrong; the test encodes the fix.
- `test_generic_function_names_are_dropped`, `test_generic_exception_names_are_stoplisted` —
  `get`, `run`, bare `Exception` carry no project-specific information.
- `test_malformed_payloads_are_survivable` — extraction is fed by a hook, so it must tolerate
  a payload shape it did not expect.

Because `extract_entities` is a pure function, these are table-driven and run in ~70 ms. That
speed is what makes it reasonable to keep adding rejection cases as new false positives turn
up in real use.

### `test_store.py` (19) — where data gets silently corrupted

The store is the only layer that can *destroy* data. Two of its failure modes are both
catastrophic and invisible in normal use:

- **Lost updates.** Merge is a read-modify-write on a shared file, and several capture
  subprocesses can run at once. `test_ingest_event_is_safe_under_concurrency` fires 24
  concurrent ingests and asserts all 24 survive. It is the only test in the suite that fails
  if the file lock is removed — and without it a missing lock would look like "the graph is
  just a bit sparse".
- **Duplicate nodes from bad keying.** `count` and `weight` *are* the ranking signal, so a
  duplicate does not merely waste space, it silently halves a score and reorders every query.
  `test_merge_bumps_count_rather_than_duplicating` and
  `test_co_occurrence_is_symmetric_and_deduplicated` pin this down; the latter proves `A↔B`
  and `B↔A` land on one edge rather than splitting weight across two.

The recovery tests exist because `load_graph` runs during **system-prompt construction**. A
raised exception there breaks session start, so `test_corrupt_graph_loads_empty`,
`test_unknown_schema_version_is_discarded` and `test_malformed_records_are_skipped_not_fatal`
prove a damaged store degrades to a smaller or empty graph instead.

`test_graph_path_matches_memory_dir` guards a deliberate piece of duplication: the store
re-derives the memory directory rather than importing `memory.paths`, for import speed. The
test fails the moment the two definitions drift, which is the only thing making that
optimisation safe to keep.

### `test_query.py` (17) — usefulness, not safety

Query is pure and read-only, so nothing here can corrupt anything. These tests are about
whether the output is *good enough to be worth reading*:

- `test_resolve_by_substring_prefers_most_observed` — typing `loader.py` must find
  `src/openharness/hooks/loader.py`. If it does not, nobody uses the feature twice.
- `test_query_ranks_by_weight` — ranking is the difference between an answer and a dump.
- `test_second_hop_surfaces_indirect_relations` — **this test encodes the entire value
  proposition.** It asserts that `AssertionError` reaches `loader.py` at two hops, a link no
  single event recorded. If this regresses, the module still works and still says nothing
  interesting.
- `test_format_empty_graph_points_at_init` — the first-run experience. A new user querying an
  empty graph should be told to run `/kg init`, not shown a blank or a traceback.

### `test_capture.py` (7) — one job: never break a turn

Capture runs after *every* tool call. If it can raise, it can break the agent loop. So every
test here is a failure mode asserting `main()` still returns 0: missing env var, malformed
JSON, a non-object payload, and a monkeypatched exception from deep inside ingest.

`test_module_runs_as_subprocess` is the one that earns its keep. The others call `main()`
in-process, which would not catch a module that cannot actually be executed as
`python -m openharness.kg.capture` — exactly how the hook invokes it.

### `test_command.py` (11) — because `/kg init` writes the user's config

Most `/kg` subcommands are read-only. `init` is not: it edits `settings.json`. Two tests carry
almost all the weight — `test_init_is_idempotent` and `test_init_preserves_existing_hooks`.
A bug in either would silently delete hooks the user configured themselves, which they would
discover much later and struggle to attribute.

`test_reset_requires_confirmation` proves the destructive path is gated behind `--yes`.

### `test_kg_query_tool.py` (7) — contract tests

The tool is a thin adapter over `query.py`, so these assert the contract rather than the
logic: it is present in the default registry (otherwise the model can never call it), it
declares `is_read_only` (otherwise a permission prompt fires on a read), its schema bounds
`depth` and `limit`, and an empty graph is not reported as an error.

### `test_integration.py` (4) — proof the extension point works

Everything above tests modules in isolation against hand-built payloads. That leaves one large
untested assumption: **that the hook system will actually invoke any of it.**

These tests build a real `HookRegistry` and `HookExecutor`, register a real
`CommandHookDefinition`, and execute `HookEvent.POST_TOOL_USE`. The subprocess spawns for
real, the `OPENHARNESS_HOOK_PAYLOAD` contract is exercised for real, and the graph file is
asserted on disk. If the payload shape in `engine/query.py` ever changes, this is the layer
that catches it — no unit test would.

`test_full_session_surfaces_indirect_relation` replays the three-event scenario from the docs
end to end, so the headline behaviour is regression-tested rather than merely demonstrated
once. `test_hook_failure_never_blocks_a_turn` confirms the failure policy holds through the
real executor, not just in `main()`.

### What is deliberately not tested

No test makes a model call or touches the network; the module has no code paths that do.
There are no timing assertions — performance is measured manually (see above) rather than
asserted, because a wall-clock threshold in CI would be flaky and would fail for reasons
unrelated to this code.

---

## Non-goals

No graph database. No embeddings or semantic search. No LLM extraction. No fifth node type.
No cross-project graph. No replacement for `MEMORY.md`. **No write path from the model** — it
reads the graph, only the hook writes it, which keeps the store trustworthy and the token cost
at zero.

Design rationale and the full worked example: [`docs/knowledge-graph.md`](../../../docs/knowledge-graph.md).
