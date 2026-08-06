"""Entity lookup and neighbourhood rendering for the knowledge graph.

Shared by the ``/kg`` slash command and the ``kg_query`` tool so both produce
identical output.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any

from openharness.kg.types import SYMMETRIC_RELS, Edge, Graph, Node

DEFAULT_LIMIT = 20
MAX_SUGGESTIONS = 5
#: Hop-1 neighbours expanded when ``depth=2``. Kept small: the second hop grows
#: multiplicatively and stops being informative fast.
SECOND_HOP_SEEDS = 5

#: How each relation reads when traversed outward vs inward.
_OUTGOING_LABELS: dict[str, str] = {
    "defines": "defines",
    "raised": "implicated in errors",
    "relates_to": "relates to",
    "calls": "calls",
    "co_occurs_with": "co-occurs with",
}
_INCOMING_LABELS: dict[str, str] = {
    "defines": "defined in",
    "raised": "raised in",
    "relates_to": "referenced by decisions",
    "calls": "called by",
    "co_occurs_with": "co-occurs with",
}

_ARROWS: dict[str, str] = {"outgoing": "→", "incoming": "←", "symmetric": "↔"}


@dataclass(frozen=True)
class RelatedGroup:
    """One relation and the nodes reachable through it."""

    rel: str
    direction: str  # "outgoing" | "incoming" | "symmetric"
    label: str
    items: list[tuple[Node, int]] = field(default_factory=list)


@dataclass(frozen=True)
class QueryResult:
    """The neighbourhood of one entity."""

    entity: str
    node: Node | None = None
    groups: list[RelatedGroup] = field(default_factory=list)
    second_hop: list[tuple[Node, int]] = field(default_factory=list)
    suggestions: list[Node] = field(default_factory=list)
    ambiguous: list[Node] = field(default_factory=list)

    @property
    def found(self) -> bool:
        """Return whether the entity resolved to a node."""
        return self.node is not None

    def to_metadata(self) -> dict[str, Any]:
        """Return a structured form for ``ToolResult.metadata``."""
        return {
            "entity": self.entity,
            "found": self.found,
            "node": self.node.to_dict() if self.node else None,
            "related": [
                {
                    "rel": group.rel,
                    "direction": group.direction,
                    "nodes": [
                        {"id": node.id, "type": node.type, "label": node.label, "weight": weight}
                        for node, weight in group.items
                    ],
                }
                for group in self.groups
            ],
            "second_hop": [
                {"id": node.id, "type": node.type, "label": node.label, "weight": weight}
                for node, weight in self.second_hop
            ],
            "suggestions": [node.id for node in self.suggestions],
        }


def resolve_entity(graph: Graph, entity: str) -> tuple[Node | None, list[Node]]:
    """Resolve free text to a node.

    Returns ``(node, candidates)``. When resolution is ambiguous the node is the
    best guess and ``candidates`` holds the runners-up, so callers can offer them.
    """
    query = entity.strip()
    if not query or not graph.nodes:
        return None, []

    exact = graph.nodes.get(query)
    if exact is not None:
        return exact, []

    lowered = query.lower()

    by_label = [node for node in graph.nodes.values() if node.label.lower() == lowered]
    if by_label:
        ranked = _rank_nodes(by_label)
        return ranked[0], ranked[1:MAX_SUGGESTIONS]

    # A bare filename ("loader.py") should find "src/.../loader.py".
    contains = [
        node
        for node in graph.nodes.values()
        if lowered in node.label.lower() or lowered in node.id.lower()
    ]
    if contains:
        ranked = _rank_nodes(contains)
        return ranked[0], ranked[1:MAX_SUGGESTIONS]

    labels = {node.label: node for node in graph.nodes.values()}
    close = difflib.get_close_matches(query, list(labels), n=MAX_SUGGESTIONS, cutoff=0.6)
    if close:
        ranked = [labels[name] for name in close]
        return ranked[0], ranked[1:]

    return None, []


def query_graph(
    graph: Graph,
    entity: str,
    *,
    depth: int = 1,
    limit: int = DEFAULT_LIMIT,
) -> QueryResult:
    """Return the neighbourhood of ``entity``, ranked by observation weight."""
    node, candidates = resolve_entity(graph, entity)
    if node is None:
        return QueryResult(entity=entity, suggestions=_top_nodes(graph, MAX_SUGGESTIONS))

    groups = _build_groups(graph, node, limit=limit)
    second_hop = _build_second_hop(graph, node, groups, limit=limit) if depth >= 2 else []
    return QueryResult(
        entity=entity,
        node=node,
        groups=groups,
        second_hop=second_hop,
        ambiguous=candidates,
    )


def format_query_result(result: QueryResult) -> str:
    """Render a query result as the text shown by ``/kg`` and ``kg_query``."""
    if result.node is None:
        lines = [f"No knowledge graph entry matching '{result.entity}'."]
        if result.suggestions:
            lines.extend(["", "Most-observed entities so far:"])
            lines.extend(
                f"  {node.id}  (seen {node.count}x)" for node in result.suggestions
            )
        else:
            lines.extend(
                [
                    "",
                    "The graph is empty. Enable capture with /kg init, then run a few tool calls.",
                ]
            )
        return "\n".join(lines)

    node = result.node
    lines = [f"{node.id}{_headline_suffix(node)}"]

    detail = _detail_line(node)
    if detail:
        lines.append(f"  {detail}")

    if not result.groups:
        lines.extend(["", "  No relations recorded yet."])

    for group in result.groups:
        lines.extend(["", f"  {_ARROWS[group.direction]} {group.label}"])
        for related, weight in group.items:
            lines.append(f"      {_pad(related.label)} {weight}x")

    if result.second_hop:
        lines.extend(["", "  ↔ two hops out"])
        for related, weight in result.second_hop:
            lines.append(f"      {_pad(related.label)} {weight}x")

    if result.ambiguous:
        lines.extend(["", "  Other matches: " + ", ".join(item.id for item in result.ambiguous)])

    return "\n".join(lines)


def _headline_suffix(node: Node) -> str:
    bits: list[str] = [f"seen {node.count}x"]
    tools = node.attrs.get("tools")
    if isinstance(tools, dict) and tools:
        detail = " · ".join(f"{name} {count}" for name, count in sorted(tools.items()))
        bits.append(f"({detail})")
    if node.first_seen and node.first_seen != node.last_seen:
        bits.append(f"first {node.first_seen[:10]}")
    if node.last_seen:
        bits.append(f"last {node.last_seen[:10]}")
    return "        " + " · ".join(bits)


def _detail_line(node: Node) -> str:
    sample = node.attrs.get("sample")
    if isinstance(sample, str) and sample.strip():
        return f"sample: {sample.strip()}"
    source = node.attrs.get("source_tool")
    if isinstance(source, str) and source:
        return f"source: {source}"
    return ""


def _build_groups(graph: Graph, node: Node, *, limit: int) -> list[RelatedGroup]:
    buckets: dict[tuple[str, str], list[tuple[Node, int]]] = {}
    for edge in graph.neighbors(node.id):
        other_id = edge.dst if edge.src == node.id else edge.src
        other = graph.nodes.get(other_id)
        if other is None or other.id == node.id:
            continue
        direction = _direction(edge, node.id)
        buckets.setdefault((edge.rel, direction), []).append((other, edge.weight))

    groups: list[RelatedGroup] = []
    for (rel, direction), items in buckets.items():
        items.sort(key=lambda pair: (pair[1], pair[0].last_seen), reverse=True)
        labels = _INCOMING_LABELS if direction == "incoming" else _OUTGOING_LABELS
        groups.append(
            RelatedGroup(
                rel=rel,
                direction=direction,
                label=labels.get(rel, rel),
                items=items[:limit],
            )
        )
    # Strongest relation first, so the most-reinforced connection leads.
    groups.sort(key=lambda group: max((weight for _, weight in group.items), default=0), reverse=True)
    return groups


def _build_second_hop(
    graph: Graph,
    node: Node,
    groups: list[RelatedGroup],
    *,
    limit: int,
) -> list[tuple[Node, int]]:
    seeds: list[Node] = []
    for group in groups:
        seeds.extend(related for related, _ in group.items)
    seen = {node.id, *(item.id for item in seeds)}

    reached: dict[str, int] = {}
    for seed in seeds[:SECOND_HOP_SEEDS]:
        for edge in graph.neighbors(seed.id):
            other_id = edge.dst if edge.src == seed.id else edge.src
            if other_id in seen:
                continue
            reached[other_id] = reached.get(other_id, 0) + edge.weight

    resolved = [
        (graph.nodes[identifier], weight)
        for identifier, weight in reached.items()
        if identifier in graph.nodes
    ]
    resolved.sort(key=lambda pair: (pair[1], pair[0].count), reverse=True)
    return resolved[:limit]


def _direction(edge: Edge, identifier: str) -> str:
    if edge.rel in SYMMETRIC_RELS:
        return "symmetric"
    return "outgoing" if edge.src == identifier else "incoming"


def _rank_nodes(nodes: list[Node]) -> list[Node]:
    return sorted(nodes, key=lambda node: (node.count, node.last_seen), reverse=True)


def _top_nodes(graph: Graph, count: int) -> list[Node]:
    return _rank_nodes(list(graph.nodes.values()))[:count]


def _pad(label: str, width: int = 52) -> str:
    return label if len(label) >= width else label + " " * (width - len(label))
