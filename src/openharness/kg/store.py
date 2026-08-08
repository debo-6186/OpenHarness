"""Persistence and merge logic for the project knowledge graph.

The store is a single JSON document living beside ``MEMORY.md`` in the project
memory directory. Every write is a lock-guarded read-modify-write followed by an
atomic replace, mirroring :mod:`openharness.memory.manager`, because several tool
calls (and therefore several capture subprocesses) can be in flight at once.

Imports here are kept deliberately narrow — this module is loaded by
``kg.capture`` after every tool call, so pulling in the wider ``openharness``
package would put real latency on the hot path.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from typing import Any

from openharness.config.paths import get_data_dir
from openharness.kg.types import (
    Edge,
    ExtractedBatch,
    Graph,
    Node,
    edge_key,
)
from openharness.utils.file_lock import exclusive_file_lock
from openharness.utils.fs import atomic_write_text

GRAPH_FILENAME = "knowledge_graph.json"
LOCK_FILENAME = ".kg.lock"

#: Growth caps. Beyond these the file gets slow to load at session start, and the
#: long tail is almost entirely one-off noise anyway.
MAX_NODES = 5_000
MAX_EDGES = 20_000

#: How many recently-seen files participate in co-occurrence linking.
RECENT_FILES_WINDOW = 10

#: Backstop for co-occurrence. An event touching more files than this is a bulk
#: operation rather than a working set, and linking its files pairwise would add
#: O(n^2) meaningless edges. Such events still contribute nodes, just no relations.
MAX_CO_OCCURRENCE_FILES = 5

#: Cap on list-valued node attributes such as ``defined_in``.
MAX_ATTR_LIST = 10


def utc_now() -> str:
    """Return the current UTC timestamp in the format used throughout the store."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def project_memory_dir(cwd: str | Path) -> Path:
    """Return the project memory directory holding the graph.

    Intentionally duplicates :func:`openharness.memory.paths.get_project_memory_dir`
    rather than importing it: that module pulls in the memory package, which is
    far too heavy for a hook that runs after every tool call. The two are kept in
    sync by ``tests/test_kg/test_store.py::test_graph_path_matches_memory_dir``.
    """
    path = Path(cwd).resolve()
    digest = sha1(str(path).encode("utf-8")).hexdigest()[:12]
    memory_dir = get_data_dir() / "memory" / f"{path.name}-{digest}"
    memory_dir.mkdir(parents=True, exist_ok=True)
    return memory_dir


def graph_path(cwd: str | Path) -> Path:
    """Return the path to the knowledge graph file for a project."""
    return project_memory_dir(cwd) / GRAPH_FILENAME


def load_graph(cwd: str | Path) -> Graph:
    """Load the graph, returning an empty one when it is missing or unreadable.

    A corrupt store must degrade to an empty graph, never raise: this is called
    while building the system prompt and from the capture hook.
    """
    path = graph_path(cwd)
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return Graph()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return Graph()
    if not isinstance(payload, dict):
        return Graph()
    return Graph.from_dict(payload)


def save_graph(cwd: str | Path, graph: Graph) -> Path:
    """Write the graph atomically and return its path."""
    path = graph_path(cwd)
    atomic_write_text(path, json.dumps(graph.to_dict(), indent=2) + "\n")
    return path


def ingest_event(
    cwd: str | Path,
    payload: dict[str, Any],
    *,
    now: str | None = None,
) -> Graph:
    """Extract entities from one tool event and merge them into the stored graph.

    Returns the graph as persisted. The whole read-modify-write is held under an
    exclusive lock so concurrent tool calls cannot clobber each other.
    """
    from openharness.kg.extract import extract_entities

    timestamp = now or utc_now()
    memory_dir = project_memory_dir(cwd)
    with exclusive_file_lock(memory_dir / LOCK_FILENAME):
        graph = load_graph(cwd)
        batch = extract_entities(payload, Path(cwd), timestamp)
        graph = merge_batch(graph, batch, timestamp)
        graph.stats["events_ingested"] = graph.stats.get("events_ingested", 0) + 1
        graph.updated_at = timestamp
        graph = prune(graph)
        save_graph(cwd, graph)
    return graph


def merge_batch(graph: Graph, batch: ExtractedBatch, now: str) -> Graph:
    """Fold an extracted batch into ``graph`` in place and return it.

    Merging is additive: re-observing an entity bumps its counter and refreshes
    ``last_seen`` rather than creating a duplicate. Counters are what make query
    output rankable, so they are the load-bearing part of this function.
    """
    for node in batch.nodes:
        _merge_node(graph, node, now)

    for edge in batch.edges:
        # Never store an edge whose endpoints are absent; it would render blank.
        if edge.src not in graph.nodes or edge.dst not in graph.nodes:
            continue
        _merge_edge(graph, edge, now)

    direct, mentions = _partition_files(graph, batch)
    batch_decisions = [node.id for node in batch.nodes if node.type == "decision"]
    _link_co_occurrences(graph, direct, mentions, now)
    _link_decisions(graph, batch_decisions, direct, now)
    # Only files the agent acted on persist as the working set. Letting mentions
    # in makes the window a clique: an incidental grep hit would otherwise link
    # to everything touched for the rest of the session.
    _update_recent_files(graph, direct)
    return graph


def prune(graph: Graph) -> Graph:
    """Evict the least valuable nodes and edges once the caps are exceeded.

    Ranking is by observation count first, recency second: a file seen once six
    months ago is the first thing to go, a file seen forty times is the last.
    """
    if len(graph.nodes) > MAX_NODES:
        ranked = sorted(
            graph.nodes.values(),
            key=lambda node: (node.count, node.last_seen),
            reverse=True,
        )
        keep = {node.id for node in ranked[:MAX_NODES]}
        graph.nodes = {key: node for key, node in graph.nodes.items() if key in keep}
        graph.edges = {
            key: edge
            for key, edge in graph.edges.items()
            if edge.src in keep and edge.dst in keep
        }
        graph.recent_files = [item for item in graph.recent_files if item in keep]

    if len(graph.edges) > MAX_EDGES:
        ranked_edges = sorted(
            graph.edges.values(),
            key=lambda edge: (edge.weight, edge.last_seen),
            reverse=True,
        )
        graph.edges = {edge.key: edge for edge in ranked_edges[:MAX_EDGES]}

    return graph


def reset_graph(cwd: str | Path) -> bool:
    """Delete the stored graph. Returns whether a file was removed."""
    path = graph_path(cwd)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return True


def _merge_node(graph: Graph, node: Node, now: str) -> None:
    existing = graph.nodes.get(node.id)
    if existing is None:
        graph.nodes[node.id] = Node(
            id=node.id,
            type=node.type,
            label=node.label,
            count=node.count,
            first_seen=node.first_seen or now,
            last_seen=node.last_seen or now,
            attrs=dict(node.attrs),
        )
        return
    graph.nodes[node.id] = Node(
        id=existing.id,
        type=existing.type,
        label=existing.label or node.label,
        count=existing.count + node.count,
        first_seen=existing.first_seen or now,
        last_seen=now,
        attrs=_merge_attrs(existing.attrs, node.attrs),
    )


def _merge_edge(graph: Graph, edge: Edge, now: str) -> None:
    key = edge_key(edge.src, edge.rel, edge.dst)
    existing = graph.edges.get(key)
    if existing is None:
        graph.edges[key] = Edge(
            src=edge.src,
            rel=edge.rel,
            dst=edge.dst,
            weight=edge.weight,
            last_seen=edge.last_seen or now,
        )
        return
    graph.edges[key] = Edge(
        src=existing.src,
        rel=existing.rel,
        dst=existing.dst,
        weight=existing.weight + edge.weight,
        last_seen=now,
    )


def _merge_attrs(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge node attributes by kind: counters sum, lists union, scalars refresh."""
    merged: dict[str, Any] = dict(existing)
    for key, value in incoming.items():
        current = merged.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            counter = dict(current)
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, int) and isinstance(counter.get(sub_key, 0), int):
                    counter[sub_key] = int(counter.get(sub_key, 0)) + sub_value
                else:
                    counter[sub_key] = sub_value
            merged[key] = counter
        elif isinstance(value, list) and isinstance(current, list):
            union = list(dict.fromkeys([*current, *value]))
            merged[key] = union[:MAX_ATTR_LIST]
        else:
            # Scalars take the newest observation, so an error's stored sample is
            # the most recent one the agent actually saw.
            merged[key] = value
    return merged


def _partition_files(graph: Graph, batch: ExtractedBatch) -> tuple[list[str], list[str]]:
    """Split an event's files into what was acted on versus merely named.

    A wide event — ``ls``, a broad ``grep``, a full test listing — names files
    the agent never worked on, so its mentions are dropped outright. Linking
    those is what produced a near-complete graph in real use: one listing of 30
    files created 435 edges and left co-occurrence carrying no information.
    """
    direct = [item for item in batch.direct_files if item in graph.nodes]
    known = set(direct)
    mentions = [
        node.id
        for node in batch.nodes
        if node.type == "file" and node.id not in known and node.id in graph.nodes
    ]
    if len(mentions) > MAX_CO_OCCURRENCE_FILES:
        mentions = []
    return direct, mentions


def _link_co_occurrences(
    graph: Graph,
    direct: list[str],
    mentions: list[str],
    now: str,
) -> None:
    """Connect the working set to itself, and to files named alongside it.

    Two rules, and the asymmetry between them is the whole point:

    - **Direct files** — what the agent opened or edited — link to each other and
      to the recent-file window. These are the real working-set relationships.
    - **Mentions** link *only* to the working set, never to each other. A file
      named in output is interesting insofar as it relates to what you were doing
      when it appeared. Linking mentions to each other means two unrelated grep
      hits become "related", which is how the relation lost its meaning.

    Files touched inside one event are rare; the useful signal is files touched
    close together *across* events, which the recent-file window supplies.
    """
    window = [item for item in graph.recent_files if item in graph.nodes]

    if direct and len(direct) <= MAX_CO_OCCURRENCE_FILES:
        for index, source in enumerate(direct):
            for target in (*direct[index + 1 :], *window):
                _add_co_occurrence(graph, source, target, now)

    anchors = [*direct, *window]
    for source in mentions:
        for target in anchors:
            _add_co_occurrence(graph, source, target, now)


def _add_co_occurrence(graph: Graph, source: str, target: str, now: str) -> None:
    if source == target or target not in graph.nodes or source not in graph.nodes:
        return
    _merge_edge(graph, Edge(src=source, rel="co_occurs_with", dst=target, last_seen=now), now)


def _link_decisions(
    graph: Graph,
    batch_decisions: list[str],
    working_set: list[str],
    now: str,
) -> None:
    """Attach a decision to whatever the agent was working on around it.

    A commit message or a completed todo rarely names files, so the useful
    context is the recent-file window rather than the event itself.
    """
    if not batch_decisions:
        return
    context = [*working_set, *graph.recent_files]
    targets = list(dict.fromkeys(item for item in context if item in graph.nodes))
    for decision in batch_decisions:
        for target in targets[:RECENT_FILES_WINDOW]:
            _merge_edge(graph, Edge(src=decision, rel="relates_to", dst=target, last_seen=now), now)


def _update_recent_files(graph: Graph, working_set: list[str]) -> None:
    """Track the files the agent is actually working on, not ones it merely saw."""
    if not working_set:
        return
    window = [*working_set, *graph.recent_files]
    graph.recent_files = list(dict.fromkeys(window))[:RECENT_FILES_WINDOW]
