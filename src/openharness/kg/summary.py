"""Session-start summary of the knowledge graph.

Injected into the runtime system prompt next to the ``# Memory`` section. Without
it the model has no way to know the graph exists, and would never call
``kg_query`` — so this short block is what makes the whole feature reachable.
"""

from __future__ import annotations

from pathlib import Path

from openharness.kg.store import load_graph
from openharness.kg.types import Graph, Node

DEFAULT_TOP_N = 8
DEFAULT_MAX_CHARS = 1_200


def format_graph_summary(
    cwd: str | Path,
    *,
    top_n: int = DEFAULT_TOP_N,
    max_chars: int = DEFAULT_MAX_CHARS,
    graph: Graph | None = None,
) -> str | None:
    """Return the prompt section, or ``None`` when there is nothing to report."""
    resolved = graph if graph is not None else load_graph(cwd)
    if resolved.is_empty:
        return None

    events = resolved.stats.get("events_ingested", 0)
    lines = [
        "# Knowledge Graph",
        (
            f"{events} tool events · {len(resolved.nodes)} nodes · {len(resolved.edges)} edges"
            + (f" · updated {resolved.updated_at[:10]}" if resolved.updated_at else "")
        ),
    ]

    hottest = _top_labels(resolved, "file", top_n)
    if hottest:
        lines.append("Hottest files: " + " · ".join(hottest))

    errors = _top_labels(resolved, "error", 5)
    if errors:
        lines.append("Recurring errors: " + " · ".join(errors))

    decisions = _top_labels(resolved, "decision", 3, with_counts=False)
    if decisions:
        lines.append("Recent decisions: " + " · ".join(decisions))

    lines.append(
        "This graph is built automatically from prior tool activity. Use the kg_query "
        "tool to look up which files change together, where a function is defined, or "
        "which files are implicated in an error before editing unfamiliar code."
    )

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _top_labels(graph: Graph, node_type: str, count: int, *, with_counts: bool = True) -> list[str]:
    nodes = [node for node in graph.nodes.values() if node.type == node_type]
    nodes.sort(key=lambda node: (node.count, node.last_seen), reverse=True)
    return [_render(node, with_counts=with_counts) for node in nodes[:count]]


def _render(node: Node, *, with_counts: bool) -> str:
    label = node.label
    if node.type == "file":
        # Long paths crowd the prompt; the tail is the identifying part.
        parts = label.split("/")
        if len(parts) > 2:
            label = "/".join(parts[-2:])
    if not with_counts:
        return label
    return f"{label} ({node.count})"
