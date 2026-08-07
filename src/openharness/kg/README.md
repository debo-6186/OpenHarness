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
/kg init            # register the capture hook in settings.json
                    # restart the session, then use the agent normally
/kg stats           # confirm it is filling
/kg loader.py       # query an entity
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
| Paths matched in `tool_output` | `file` nodes, recorded in `attrs.mentions` |
| `def` / `class` / `function` / `fn` / `func` in output | `function` nodes + `defines` edges |
| Pytest `E   XError`, tracebacks, `error TS1234`, `error[E0433]` | `error` nodes with a sample line |
| `tool_is_error` **and** files present | `raised` edges |
| Files across the recent-file window | `co_occurs_with` edges |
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

`raised` edges are drawn **only when the tool actually failed**, so reading an
`except ValueError:` clause is not mistaken for a failure. Output is truncated to 20 000
characters before any regex runs, which bounds worst-case latency.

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
pytest tests/test_kg tests/test_tools/test_kg_query_tool.py -q     # 94 tests
```

| File | Tests | Focus |
|---|---|---|
| `test_extract.py` | 29 | Rejection cases, per-language definitions, error formats, truncation, malformed payloads |
| `test_store.py` | 19 | Merge semantics, corrupt-file recovery, symmetric dedup, prune order, 24-way concurrent ingest |
| `test_query.py` | 17 | Resolution ladder, ranking, second hop, empty-graph rendering |
| `test_command.py` | 11 | `/kg` subcommands, including hook registration idempotence |
| `test_capture.py` | 7 | Every failure mode still exits 0 |
| `test_kg_query_tool.py` | 7 | Registration, read-only flag, schema, metadata |
| `test_integration.py` | 4 | End to end through the real `HookExecutor` |

Tests redirect storage with `OPENHARNESS_DATA_DIR`, so none touch a real memory directory.

---

## Non-goals

No graph database. No embeddings or semantic search. No LLM extraction. No fifth node type.
No cross-project graph. No replacement for `MEMORY.md`. **No write path from the model** — it
reads the graph, only the hook writes it, which keeps the store trustworthy and the token cost
at zero.

Design rationale and the full worked example: [`docs/knowledge-graph.md`](../../../docs/knowledge-graph.md).
