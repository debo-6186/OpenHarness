"""Knowledge graph data model.

Deliberately stdlib-only: these types are imported by ``kg.capture``, which runs
as a subprocess after *every* tool call, so the import graph is kept minimal.
See ``docs/knowledge-graph.md`` for the design rationale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = 1

NodeType = Literal["file", "function", "error", "decision"]
EdgeRel = Literal["co_occurs_with", "defines", "calls", "raised", "relates_to"]

NODE_TYPES: tuple[str, ...] = ("file", "function", "error", "decision")
EDGE_RELS: tuple[str, ...] = ("co_occurs_with", "defines", "calls", "raised", "relates_to")

#: Relations whose endpoints carry no direction. Stored with endpoints sorted so
#: observing ``A -> B`` and ``B -> A`` increments a single edge.
SYMMETRIC_RELS: frozenset[str] = frozenset({"co_occurs_with"})


def node_id(node_type: str, label: str) -> str:
    """Return the namespaced identifier for a node.

    Namespacing by type keeps ``file:foo`` and ``function:foo`` distinct.
    """
    return f"{node_type}:{label}"


def edge_key(src: str, rel: str, dst: str) -> str:
    """Return the storage key for an edge, canonicalizing symmetric relations."""
    if rel in SYMMETRIC_RELS and dst < src:
        src, dst = dst, src
    return f"{src}|{rel}|{dst}"


@dataclass(frozen=True)
class Node:
    """One entity in the graph."""

    id: str
    type: str
    label: str
    count: int = 1
    first_seen: str = ""
    last_seen: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON representation."""
        return {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "count": self.count,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "attrs": self.attrs,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Node | None:
        """Build a node from JSON, returning ``None`` when the record is unusable."""
        identifier = payload.get("id")
        node_type = payload.get("type")
        if not isinstance(identifier, str) or not identifier:
            return None
        if node_type not in NODE_TYPES:
            return None
        attrs = payload.get("attrs")
        return cls(
            id=identifier,
            type=node_type,
            label=str(payload.get("label") or identifier.split(":", 1)[-1]),
            count=_coerce_int(payload.get("count"), default=1),
            first_seen=str(payload.get("first_seen") or ""),
            last_seen=str(payload.get("last_seen") or ""),
            attrs=attrs if isinstance(attrs, dict) else {},
        )


@dataclass(frozen=True)
class Edge:
    """One labelled relation between two nodes."""

    src: str
    rel: str
    dst: str
    weight: int = 1
    last_seen: str = ""

    @property
    def key(self) -> str:
        """Return the storage key for this edge."""
        return edge_key(self.src, self.rel, self.dst)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON representation."""
        return {
            "src": self.src,
            "rel": self.rel,
            "dst": self.dst,
            "weight": self.weight,
            "last_seen": self.last_seen,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Edge | None:
        """Build an edge from JSON, returning ``None`` when the record is unusable."""
        src = payload.get("src")
        dst = payload.get("dst")
        rel = payload.get("rel")
        if not isinstance(src, str) or not isinstance(dst, str) or not src or not dst:
            return None
        if rel not in EDGE_RELS:
            return None
        return cls(
            src=src,
            rel=rel,
            dst=dst,
            weight=_coerce_int(payload.get("weight"), default=1),
            last_seen=str(payload.get("last_seen") or ""),
        )


@dataclass(frozen=True)
class ExtractedBatch:
    """Entities and relations pulled out of a single tool event."""

    nodes: tuple[Node, ...] = ()
    edges: tuple[Edge, ...] = ()
    direct_files: tuple[str, ...] = ()
    """IDs of files the tool *acted on*, as opposed to merely named in its output.

    Only these drive co-occurrence. A ``bash`` call printing a directory listing
    mentions dozens of files without the agent working on any of them; linking
    those pairwise produces a near-complete graph in which co-occurrence means
    nothing. See ``store._link_co_occurrences``.
    """

    @property
    def is_empty(self) -> bool:
        """Return whether the batch contributes nothing."""
        return not self.nodes and not self.edges


@dataclass
class Graph:
    """The full knowledge graph for one project."""

    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[str, Edge] = field(default_factory=dict)
    recent_files: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    updated_at: str = ""

    @property
    def is_empty(self) -> bool:
        """Return whether the graph holds nothing worth reporting."""
        return not self.nodes

    def neighbors(self, identifier: str) -> list[Edge]:
        """Return every edge touching ``identifier``."""
        return [
            edge
            for edge in self.edges.values()
            if edge.src == identifier or edge.dst == identifier
        ]

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON representation."""
        return {
            "schema_version": SCHEMA_VERSION,
            "updated_at": self.updated_at,
            "stats": self.stats,
            "recent_files": self.recent_files,
            "nodes": {key: node.to_dict() for key, node in self.nodes.items()},
            "edges": {key: edge.to_dict() for key, edge in self.edges.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Graph:
        """Build a graph from JSON, skipping any record that fails validation.

        Malformed records are dropped rather than raised on: a corrupt graph must
        degrade to a smaller graph, never to a broken session.
        """
        if not isinstance(payload, dict):
            return cls()
        if _coerce_int(payload.get("schema_version"), default=0) != SCHEMA_VERSION:
            return cls()

        nodes: dict[str, Node] = {}
        raw_nodes = payload.get("nodes")
        if isinstance(raw_nodes, dict):
            for record in raw_nodes.values():
                if not isinstance(record, dict):
                    continue
                node = Node.from_dict(record)
                if node is not None:
                    nodes[node.id] = node

        edges: dict[str, Edge] = {}
        raw_edges = payload.get("edges")
        if isinstance(raw_edges, dict):
            for record in raw_edges.values():
                if not isinstance(record, dict):
                    continue
                edge = Edge.from_dict(record)
                # Drop dangling edges; they would render as blank rows in queries.
                if edge is not None and edge.src in nodes and edge.dst in nodes:
                    edges[edge.key] = edge

        raw_recent = payload.get("recent_files")
        recent = [item for item in raw_recent if isinstance(item, str)] if isinstance(raw_recent, list) else []

        raw_stats = payload.get("stats")
        stats = (
            {str(key): _coerce_int(value, default=0) for key, value in raw_stats.items()}
            if isinstance(raw_stats, dict)
            else {}
        )

        return cls(
            nodes=nodes,
            edges=edges,
            recent_files=recent,
            stats=stats,
            updated_at=str(payload.get("updated_at") or ""),
        )


def _coerce_int(value: Any, *, default: int) -> int:
    """Return ``value`` as an int, falling back to ``default``."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
