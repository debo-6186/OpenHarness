"""Tests for knowledge graph persistence and merge semantics."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from openharness.kg.store import (
    MAX_ATTR_LIST,
    MAX_CO_OCCURRENCE_FILES,
    RECENT_FILES_WINDOW,
    graph_path,
    ingest_event,
    load_graph,
    merge_batch,
    project_memory_dir,
    prune,
    reset_graph,
    save_graph,
)
from openharness.kg.types import Edge, ExtractedBatch, Graph, Node

NOW = "2026-08-06T00:00:00Z"
LATER = "2026-08-07T00:00:00Z"


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENHARNESS_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    return root


def _write(root: Path, relative: str) -> str:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x\n", encoding="utf-8")
    return relative


def _event(**overrides) -> dict:
    payload = {
        "tool_name": "file_read",
        "tool_input": {},
        "tool_output": "",
        "tool_is_error": False,
        "event": "post_tool_use",
    }
    payload.update(overrides)
    return payload


def _node(identifier: str, node_type: str = "file", **kwargs) -> Node:
    return Node(id=identifier, type=node_type, label=identifier.split(":", 1)[-1], **kwargs)


def test_graph_path_matches_memory_dir(project: Path):
    """``kg.store`` duplicates the memory-dir derivation for import speed.

    If this fails the two have drifted and the graph would land somewhere other
    than the project's memory directory.
    """
    from openharness.memory.paths import get_project_memory_dir

    assert project_memory_dir(project) == get_project_memory_dir(project)
    assert graph_path(project).parent == get_project_memory_dir(project)


def test_missing_graph_loads_empty(project: Path):
    graph = load_graph(project)
    assert graph.is_empty
    assert graph.nodes == {}


def test_corrupt_graph_loads_empty(project: Path):
    path = graph_path(project)
    path.write_text("{not json at all", encoding="utf-8")
    assert load_graph(project).is_empty


def test_unknown_schema_version_is_discarded(project: Path):
    graph_path(project).write_text(
        json.dumps({"schema_version": 999, "nodes": {"file:a.py": {}}}), encoding="utf-8"
    )
    assert load_graph(project).is_empty


def test_malformed_records_are_skipped_not_fatal(project: Path):
    payload = {
        "schema_version": 1,
        "nodes": {
            "good": {"id": "file:a.py", "type": "file", "label": "a.py"},
            "bad_type": {"id": "file:b.py", "type": "banana", "label": "b.py"},
            "no_id": {"type": "file", "label": "c.py"},
        },
        "edges": {"dangling": {"src": "file:a.py", "rel": "defines", "dst": "function:missing"}},
    }
    graph_path(project).write_text(json.dumps(payload), encoding="utf-8")
    graph = load_graph(project)
    assert set(graph.nodes) == {"file:a.py"}
    assert graph.edges == {}


def test_round_trip_preserves_content(project: Path):
    graph = Graph(
        nodes={"file:a.py": _node("file:a.py", count=3, first_seen=NOW, last_seen=LATER)},
        stats={"events_ingested": 7},
        updated_at=LATER,
    )
    save_graph(project, graph)
    restored = load_graph(project)
    assert restored.nodes["file:a.py"].count == 3
    assert restored.stats["events_ingested"] == 7
    assert restored.updated_at == LATER


def test_merge_bumps_count_rather_than_duplicating():
    graph = Graph()
    batch = ExtractedBatch(nodes=(_node("file:a.py", attrs={"tools": {"file_read": 1}}),))
    merge_batch(graph, batch, NOW)
    merge_batch(graph, batch, LATER)
    assert len(graph.nodes) == 1
    node = graph.nodes["file:a.py"]
    assert node.count == 2
    assert node.first_seen == NOW
    assert node.last_seen == LATER
    assert node.attrs["tools"] == {"file_read": 2}


def test_merge_sums_tool_counters_across_tools():
    graph = Graph()
    merge_batch(graph, ExtractedBatch(nodes=(_node("file:a.py", attrs={"tools": {"file_read": 1}}),)), NOW)
    merge_batch(graph, ExtractedBatch(nodes=(_node("file:a.py", attrs={"tools": {"file_edit": 1}}),)), NOW)
    assert graph.nodes["file:a.py"].attrs["tools"] == {"file_read": 1, "file_edit": 1}


def test_merge_unions_list_attributes_with_cap():
    graph = Graph()
    for index in range(MAX_ATTR_LIST + 5):
        merge_batch(
            graph,
            ExtractedBatch(nodes=(_node("function:f", "function", attrs={"defined_in": [f"m{index}.py"]}),)),
            NOW,
        )
    assert len(graph.nodes["function:f"].attrs["defined_in"]) == MAX_ATTR_LIST


def test_scalar_attributes_take_newest_value():
    graph = Graph()
    merge_batch(graph, ExtractedBatch(nodes=(_node("error:E", "error", attrs={"sample": "old"}),)), NOW)
    merge_batch(graph, ExtractedBatch(nodes=(_node("error:E", "error", attrs={"sample": "new"}),)), LATER)
    assert graph.nodes["error:E"].attrs["sample"] == "new"


def test_edges_with_missing_endpoints_are_dropped():
    graph = Graph()
    batch = ExtractedBatch(
        nodes=(_node("file:a.py"),),
        edges=(Edge(src="file:a.py", rel="defines", dst="function:ghost"),),
    )
    merge_batch(graph, batch, NOW)
    assert graph.edges == {}


def test_co_occurrence_is_symmetric_and_deduplicated():
    """A↔B observed in either order must land on one edge, not two."""
    graph = Graph()
    for identifier, when in (("file:a.py", NOW), ("file:b.py", NOW), ("file:a.py", LATER)):
        merge_batch(
            graph,
            ExtractedBatch(nodes=(_node(identifier),), direct_files=(identifier,)),
            when,
        )

    co_edges = [edge for edge in graph.edges.values() if edge.rel == "co_occurs_with"]
    assert len(co_edges) == 1
    assert co_edges[0].weight == 2


def test_bulk_listing_creates_no_relations():
    """Regression: a wide listing must not link everything to everything.

    Observed in real use — one ``bash`` call printed 30 filenames and generated
    435 co-occurrence edges, producing a near-complete graph in which the
    relation carried no information at all.
    """
    graph = Graph()
    mentioned = tuple(_node(f"file:m{index}.py") for index in range(30))
    merge_batch(graph, ExtractedBatch(nodes=mentioned, direct_files=()), NOW)

    assert len(graph.nodes) == 30, "mentions should still become nodes"
    assert graph.edges == {}, "a bulk listing must not create edges"
    assert graph.recent_files == [], "a bulk listing must not enter the working set"


def test_narrow_mentions_still_count_as_a_working_set():
    """A test run naming the file that failed is signal, not noise.

    This is the case that makes the feature valuable, so mentions must survive
    when the event is narrow.
    """
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(nodes=(_node("file:src/app.py"),), direct_files=("file:src/app.py",)),
        NOW,
    )
    # A failing test run: the test file appears only in the output.
    merge_batch(
        graph,
        ExtractedBatch(nodes=(_node("file:tests/test_app.py"),), direct_files=()),
        LATER,
    )
    co_edges = [edge for edge in graph.edges.values() if edge.rel == "co_occurs_with"]
    assert len(co_edges) == 1
    assert {co_edges[0].src, co_edges[0].dst} == {"file:src/app.py", "file:tests/test_app.py"}


def test_mentions_never_enter_the_working_set():
    """Regression: an incidental grep hit must not join the persistent window.

    Observed in real use — a grep for "chunk" matched ``app/auth.py``, which then
    entered ``recent_files`` and linked to every file touched for the rest of the
    session, turning a 6-node graph into a complete one with 15 edges.
    """
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(
            nodes=(_node("file:app/auth.py"), _node("file:scripts/build.py")),
            direct_files=(),
        ),
        NOW,
    )
    assert graph.recent_files == []

    # Files opened afterwards must not become "related" to those grep hits.
    for identifier in ("file:core/rag.py", "file:core/config.py"):
        merge_batch(
            graph,
            ExtractedBatch(nodes=(_node(identifier),), direct_files=(identifier,)),
            LATER,
        )

    partners = {
        (edge.src if edge.dst == "file:app/auth.py" else edge.dst)
        for edge in graph.edges.values()
        if "file:app/auth.py" in (edge.src, edge.dst)
    }
    assert partners == set(), "an incidental grep hit must relate to nothing"


def test_mentions_do_not_relate_to_each_other():
    """Two unrelated files matching one grep are not thereby related."""
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(
            nodes=(_node("file:a.py"), _node("file:b.py"), _node("file:c.py")),
            direct_files=(),
        ),
        NOW,
    )
    assert len(graph.nodes) == 3, "mentions should still be recorded as nodes"
    assert graph.edges == {}


def test_mentions_relate_to_the_file_being_worked_on():
    """A file named while reading another *is* related to it."""
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(
            nodes=(_node("file:core/rag.py"), _node("file:core/store.py")),
            direct_files=("file:core/rag.py",),
        ),
        NOW,
    )
    co_edges = [edge for edge in graph.edges.values() if edge.rel == "co_occurs_with"]
    assert len(co_edges) == 1
    assert {co_edges[0].src, co_edges[0].dst} == {"file:core/rag.py", "file:core/store.py"}


def test_direct_files_survive_a_wide_event():
    """Above the cap, only what was acted on directly is trusted."""
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(nodes=(_node("file:anchor.py"),), direct_files=("file:anchor.py",)),
        NOW,
    )
    nodes = (_node("file:edited.py"),) + tuple(
        _node(f"file:listed{index}.py") for index in range(MAX_CO_OCCURRENCE_FILES + 2)
    )
    merge_batch(graph, ExtractedBatch(nodes=nodes, direct_files=("file:edited.py",)), LATER)

    partners = {
        (edge.src if edge.dst == "file:edited.py" else edge.dst)
        for edge in graph.edges.values()
        if edge.rel == "co_occurs_with"
    }
    assert partners == {"file:anchor.py"}, "listed files must not become partners"


def test_direct_files_still_co_occur():
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(nodes=(_node("file:a.py"),), direct_files=("file:a.py",)),
        NOW,
    )
    merge_batch(
        graph,
        ExtractedBatch(nodes=(_node("file:b.py"),), direct_files=("file:b.py",)),
        LATER,
    )
    co_edges = [edge for edge in graph.edges.values() if edge.rel == "co_occurs_with"]
    assert len(co_edges) == 1
    assert {co_edges[0].src, co_edges[0].dst} == {"file:a.py", "file:b.py"}


def test_wide_events_skip_co_occurrence():
    """Backstop: even directly-touched files are dropped past the cap."""
    graph = Graph()
    count = MAX_CO_OCCURRENCE_FILES + 1
    nodes = tuple(_node(f"file:w{index}.py") for index in range(count))
    merge_batch(
        graph,
        ExtractedBatch(nodes=nodes, direct_files=tuple(node.id for node in nodes)),
        NOW,
    )
    assert len(graph.nodes) == count
    assert [edge for edge in graph.edges.values() if edge.rel == "co_occurs_with"] == []


def test_narrow_events_still_link_within_the_event():
    graph = Graph()
    nodes = tuple(_node(f"file:n{index}.py") for index in range(3))
    merge_batch(
        graph,
        ExtractedBatch(nodes=nodes, direct_files=tuple(node.id for node in nodes)),
        NOW,
    )
    co_edges = [edge for edge in graph.edges.values() if edge.rel == "co_occurs_with"]
    assert len(co_edges) == 3  # 3 files -> 3 pairs


def test_recent_files_window_is_bounded():
    graph = Graph()
    for index in range(RECENT_FILES_WINDOW + 6):
        identifier = f"file:f{index}.py"
        merge_batch(
            graph,
            ExtractedBatch(nodes=(_node(identifier),), direct_files=(identifier,)),
            NOW,
        )
    assert len(graph.recent_files) == RECENT_FILES_WINDOW


def test_decisions_link_to_recent_files():
    graph = Graph()
    merge_batch(
        graph,
        ExtractedBatch(nodes=(_node("file:a.py"),), direct_files=("file:a.py",)),
        NOW,
    )
    merge_batch(graph, ExtractedBatch(nodes=(_node("decision:ship-it", "decision"),)), LATER)
    relates = [edge for edge in graph.edges.values() if edge.rel == "relates_to"]
    assert len(relates) == 1
    assert relates[0].src == "decision:ship-it"
    assert relates[0].dst == "file:a.py"


def test_prune_evicts_lowest_count_first():
    graph = Graph()
    for index in range(12):
        identifier = f"file:f{index}.py"
        graph.nodes[identifier] = _node(identifier, count=index, last_seen=NOW)
    graph.recent_files = ["file:f0.py", "file:f11.py"]

    from openharness.kg import store

    original = store.MAX_NODES
    try:
        store.MAX_NODES = 5
        prune(graph)
    finally:
        store.MAX_NODES = original

    assert len(graph.nodes) == 5
    assert "file:f11.py" in graph.nodes
    assert "file:f0.py" not in graph.nodes
    # Recent files must not point at evicted nodes.
    assert graph.recent_files == ["file:f11.py"]


def test_prune_drops_edges_of_evicted_nodes():
    graph = Graph(
        nodes={
            "file:keep.py": _node("file:keep.py", count=100),
            "file:drop.py": _node("file:drop.py", count=1),
        },
        edges={
            "file:keep.py|co_occurs_with|file:drop.py": Edge(
                src="file:keep.py", rel="co_occurs_with", dst="file:drop.py"
            )
        },
    )

    from openharness.kg import store

    original = store.MAX_NODES
    try:
        store.MAX_NODES = 1
        prune(graph)
    finally:
        store.MAX_NODES = original

    assert set(graph.nodes) == {"file:keep.py"}
    assert graph.edges == {}


def test_ingest_event_writes_and_counts(project: Path):
    _write(project, "src/app.py")
    graph = ingest_event(project, _event(tool_input={"file_path": "src/app.py"}))
    assert graph.stats["events_ingested"] == 1
    assert graph_path(project).exists()

    graph = ingest_event(project, _event(tool_input={"file_path": "src/app.py"}))
    assert graph.stats["events_ingested"] == 2
    assert graph.nodes["file:src/app.py"].count == 2


def test_ingest_event_is_safe_under_concurrency(project: Path):
    """Each capture subprocess does a read-modify-write; none may be lost."""
    _write(project, "src/app.py")
    event = _event(tool_input={"file_path": "src/app.py"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: ingest_event(project, event), range(24)))

    graph = load_graph(project)
    assert graph.stats["events_ingested"] == 24
    assert graph.nodes["file:src/app.py"].count == 24


def test_reset_graph(project: Path):
    _write(project, "src/app.py")
    ingest_event(project, _event(tool_input={"file_path": "src/app.py"}))
    assert reset_graph(project) is True
    assert reset_graph(project) is False
    assert load_graph(project).is_empty
