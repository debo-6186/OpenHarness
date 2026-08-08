# Demo

Screen recording of the knowledge graph memory feature:

**https://youtu.be/t3lUVlxP4H4**

## What it covers

The knowledge graph is a structured memory that sits beside OpenHarness's flat
`MEMORY.md` store. It fills itself from a `post_tool_use` hook using rule-based
extraction — no model calls and no tokens — recording the files, functions,
errors and decisions an agent touches, along with the relations between them.

The point is answering questions the flat store cannot: *what is related to this?*
Querying an error can surface the file that was edited just before it, a link no
single event ever recorded.

## Reproducing it

```bash
cd /path/to/any/repo
oh
```

```
/kg init          # register the capture hook, then restart the session
```

Use the agent normally — every tool call feeds the graph. Then:

```
/kg stats         # events, nodes, edges
/kg list          # every entity, most-observed first
/kg list error    # filtered by type
/kg <entity>      # one entity and its neighbours
```

The model reaches the same data through the `kg_query` tool, which it is told
about in a summary injected at session start.

## Further reading

- [`src/openharness/kg/README.md`](../src/openharness/kg/README.md) — module documentation
- [`docs/knowledge-graph.md`](../docs/knowledge-graph.md) — design rationale
