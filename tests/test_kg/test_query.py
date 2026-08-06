"""Tests for knowledge graph lookup, ranking, and rendering."""

from __future__ import annotations

from openharness.kg.query import format_query_result, query_graph, resolve_entity
from openharness.kg.types import Edge, Graph, Node

NOW = "2026-08-06T00:00:00Z"


def _node(identifier: str, node_type: str = "file", count: int = 1, **attrs) -> Node:
    return Node(
        id=identifier,
        type=node_type,
        label=identifier.split(":", 1)[-1],
        count=count,
        first_seen=NOW,
        last_seen=NOW,
        attrs=attrs,
    )


def _graph() -> Graph:
    nodes = {
        node.id: node
        for node in (
            _node("file:src/hooks/loader.py", count=12, tools={"file_read": 8, "file_edit": 4}),
            _node("file:src/hooks/executor.py", count=8),
            _node("file:tests/test_priority.py", count=5),
            _node("function:HookRegistry", "function", count=3),
            _node("error:AssertionError", "error", count=4, sample="AssertionError: assert 1 == 2"),
            _node("decision:use-command-hook", "decision", count=1, source_tool="git_commit"),
        )
    }
    edges = {}
    for edge in (
        Edge("file:src/hooks/loader.py", "defines", "function:HookRegistry", weight=3, last_seen=NOW),
        Edge("file:src/hooks/executor.py", "co_occurs_with", "file:src/hooks/loader.py", weight=7, last_seen=NOW),
        Edge("file:tests/test_priority.py", "co_occurs_with", "file:src/hooks/loader.py", weight=3, last_seen=NOW),
        Edge("file:tests/test_priority.py", "raised", "error:AssertionError", weight=4, last_seen=NOW),
        Edge("decision:use-command-hook", "relates_to", "file:src/hooks/loader.py", weight=1, last_seen=NOW),
    ):
        edges[edge.key] = edge
    return Graph(nodes=nodes, edges=edges, stats={"events_ingested": 40}, updated_at=NOW)


def test_resolve_exact_id():
    node, others = resolve_entity(_graph(), "file:src/hooks/loader.py")
    assert node is not None and node.id == "file:src/hooks/loader.py"
    assert others == []


def test_resolve_by_substring_prefers_most_observed():
    """A bare filename should find the full path."""
    node, _ = resolve_entity(_graph(), "loader.py")
    assert node is not None and node.id == "file:src/hooks/loader.py"


def test_resolve_is_case_insensitive():
    node, _ = resolve_entity(_graph(), "assertionerror")
    assert node is not None and node.id == "error:AssertionError"


def test_resolve_fuzzy_match():
    node, _ = resolve_entity(_graph(), "AssertionErrr")
    assert node is not None and node.id == "error:AssertionError"


def test_resolve_miss_returns_none():
    node, others = resolve_entity(_graph(), "completely-unrelated-zzz")
    assert node is None and others == []


def test_resolve_empty_graph():
    node, others = resolve_entity(Graph(), "anything")
    assert node is None and others == []


def test_query_groups_by_relation_and_direction():
    result = query_graph(_graph(), "file:src/hooks/loader.py")
    assert result.found
    by_rel = {(group.rel, group.direction) for group in result.groups}
    assert ("defines", "outgoing") in by_rel
    assert ("co_occurs_with", "symmetric") in by_rel
    assert ("relates_to", "incoming") in by_rel


def test_query_ranks_by_weight():
    result = query_graph(_graph(), "file:src/hooks/loader.py")
    co_group = next(group for group in result.groups if group.rel == "co_occurs_with")
    labels = [node.label for node, _ in co_group.items]
    assert labels == ["src/hooks/executor.py", "tests/test_priority.py"]


def test_query_respects_limit():
    result = query_graph(_graph(), "file:src/hooks/loader.py", limit=1)
    co_group = next(group for group in result.groups if group.rel == "co_occurs_with")
    assert len(co_group.items) == 1


def test_second_hop_surfaces_indirect_relations():
    """The headline capability: AssertionError reaches loader.py at two hops."""
    depth_one = query_graph(_graph(), "error:AssertionError", depth=1)
    assert depth_one.second_hop == []

    depth_two = query_graph(_graph(), "error:AssertionError", depth=2)
    reached = {node.id for node, _ in depth_two.second_hop}
    assert "file:src/hooks/loader.py" in reached
    assert "error:AssertionError" not in reached


def test_query_miss_offers_suggestions():
    result = query_graph(_graph(), "nothing-like-this-zzz")
    assert not result.found
    assert result.suggestions
    assert result.suggestions[0].id == "file:src/hooks/loader.py"


def test_format_includes_counts_and_arrows():
    text = format_query_result(query_graph(_graph(), "file:src/hooks/loader.py"))
    assert "file:src/hooks/loader.py" in text
    assert "seen 12x" in text
    assert "file_edit 4" in text
    assert "→ defines" in text
    assert "↔ co-occurs with" in text
    assert "7x" in text


def test_format_shows_error_sample():
    text = format_query_result(query_graph(_graph(), "error:AssertionError"))
    assert "sample: AssertionError: assert 1 == 2" in text
    assert "← raised in" in text


def test_format_miss_lists_suggestions():
    text = format_query_result(query_graph(_graph(), "nothing-like-this-zzz"))
    assert "No knowledge graph entry" in text
    assert "Most-observed entities" in text


def test_format_empty_graph_points_at_init():
    text = format_query_result(query_graph(Graph(), "anything"))
    assert "graph is empty" in text
    assert "/kg init" in text


def test_format_node_without_relations():
    graph = Graph(nodes={"file:lonely.py": _node("file:lonely.py")})
    text = format_query_result(query_graph(graph, "file:lonely.py"))
    assert "No relations recorded yet." in text


def test_metadata_is_structured():
    metadata = query_graph(_graph(), "file:src/hooks/loader.py", depth=2).to_metadata()
    assert metadata["found"] is True
    assert metadata["node"]["id"] == "file:src/hooks/loader.py"
    assert any(group["rel"] == "defines" for group in metadata["related"])
