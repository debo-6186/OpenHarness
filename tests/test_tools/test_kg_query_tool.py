"""Tests for the kg_query tool."""

from __future__ import annotations

from pathlib import Path

import pytest

from openharness.kg import ingest_event
from openharness.tools import create_default_tool_registry
from openharness.tools.base import ToolExecutionContext
from openharness.tools.kg_query_tool import KnowledgeGraphQueryInput, KnowledgeGraphQueryTool


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENHARNESS_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def compute_totals():\n    pass\n", encoding="utf-8")
    return root


def _seed(project: Path) -> None:
    ingest_event(
        project,
        {
            "tool_name": "file_read",
            "tool_input": {"file_path": "src/app.py"},
            "tool_output": "def compute_totals():\n    pass\n",
            "tool_is_error": False,
        },
    )


async def _run(project: Path, **kwargs) -> object:
    tool = KnowledgeGraphQueryTool()
    return await tool.execute(
        KnowledgeGraphQueryInput(**kwargs),
        ToolExecutionContext(cwd=project),
    )


def test_tool_is_registered_by_default():
    tool = create_default_tool_registry().get("kg_query")
    assert tool is not None
    assert isinstance(tool, KnowledgeGraphQueryTool)


def test_tool_is_read_only():
    tool = KnowledgeGraphQueryTool()
    assert tool.is_read_only(KnowledgeGraphQueryInput(entity="anything")) is True


def test_api_schema_exposes_entity():
    schema = KnowledgeGraphQueryTool().to_api_schema()
    assert schema["name"] == "kg_query"
    assert "entity" in schema["input_schema"]["properties"]


@pytest.mark.asyncio
async def test_query_returns_neighbours(project: Path):
    _seed(project)
    result = await _run(project, entity="app.py")
    assert not result.is_error
    assert "file:src/app.py" in result.output
    assert "compute_totals" in result.output
    assert result.metadata["found"] is True
    assert result.metadata["graph_nodes"] == 2


@pytest.mark.asyncio
async def test_empty_graph_is_not_an_error(project: Path):
    result = await _run(project, entity="anything")
    assert not result.is_error
    assert "graph is empty" in result.output
    assert result.metadata["found"] is False


@pytest.mark.asyncio
async def test_depth_two_is_accepted(project: Path):
    _seed(project)
    result = await _run(project, entity="app.py", depth=2)
    assert not result.is_error
    assert "second_hop" in result.metadata


@pytest.mark.asyncio
async def test_limit_is_bounded_by_schema():
    with pytest.raises(ValueError):
        KnowledgeGraphQueryInput(entity="x", limit=1000)
    with pytest.raises(ValueError):
        KnowledgeGraphQueryInput(entity="x", depth=5)
