"""End-to-end tests: real hook executor -> capture subprocess -> graph -> query.

This is the test that proves the extension point actually works, rather than just
the modules in isolation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from openharness.hooks import HookEvent, HookExecutionContext, HookExecutor
from openharness.hooks.loader import HookRegistry
from openharness.hooks.schemas import CommandHookDefinition
from openharness.kg import format_graph_summary, format_query_result, load_graph, query_graph

CAPTURE_COMMAND = f"{sys.executable} -m openharness.kg.capture"


class _UnusedApiClient:
    """The command-hook path never calls the model."""

    async def stream_message(self, request):  # pragma: no cover - defensive
        raise AssertionError("command hooks must not reach the API client")
        yield


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENHARNESS_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src" / "hooks").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src" / "hooks" / "loader.py").write_text(
        "class HookRegistry:\n    def register(self, event, hook):\n        pass\n", encoding="utf-8"
    )
    (root / "src" / "hooks" / "executor.py").write_text("def execute_all():\n    pass\n", encoding="utf-8")
    (root / "tests" / "test_priority.py").write_text("def test_order():\n    assert True\n", encoding="utf-8")
    return root


def _executor(project: Path) -> HookExecutor:
    registry = HookRegistry()
    registry.register(
        HookEvent.POST_TOOL_USE,
        CommandHookDefinition(
            command=CAPTURE_COMMAND,
            timeout_seconds=30,
            block_on_failure=False,
            priority=-10,
        ),
    )
    return HookExecutor(
        registry,
        HookExecutionContext(cwd=project, api_client=_UnusedApiClient(), default_model="unused"),
    )


def _event(**overrides) -> dict:
    payload = {
        "tool_name": "file_read",
        "tool_input": {},
        "tool_output": "",
        "tool_is_error": False,
        "event": HookEvent.POST_TOOL_USE.value,
    }
    payload.update(overrides)
    return payload


@pytest.mark.asyncio
async def test_hook_populates_graph(project: Path):
    executor = _executor(project)
    result = await executor.execute(
        HookEvent.POST_TOOL_USE,
        _event(
            tool_input={"file_path": "src/hooks/loader.py"},
            tool_output="class HookRegistry:\n    def register(self, event, hook):\n        pass\n",
        ),
    )

    assert result.blocked is False
    graph = load_graph(project)
    assert "file:src/hooks/loader.py" in graph.nodes
    assert "function:HookRegistry" in graph.nodes
    assert graph.stats["events_ingested"] == 1


@pytest.mark.asyncio
async def test_full_session_surfaces_indirect_relation(project: Path):
    """Read, edit, then fail a test -- the error must reach the edited file."""
    executor = _executor(project)

    await executor.execute(
        HookEvent.POST_TOOL_USE,
        _event(tool_input={"file_path": "src/hooks/loader.py"}, tool_output="class HookRegistry:\n    pass\n"),
    )
    await executor.execute(
        HookEvent.POST_TOOL_USE,
        _event(tool_name="file_edit", tool_input={"file_path": "src/hooks/loader.py"}, tool_output="edited"),
    )
    await executor.execute(
        HookEvent.POST_TOOL_USE,
        _event(
            tool_name="bash",
            tool_input={"command": "pytest tests/ -q"},
            tool_output=(
                "tests/test_priority.py::test_order FAILED\n"
                "E   AssertionError: assert 'a' == 'b'\n"
                "1 failed\n"
            ),
            tool_is_error=True,
        ),
    )

    graph = load_graph(project)
    assert graph.stats["events_ingested"] == 3
    assert graph.nodes["file:src/hooks/loader.py"].count == 2

    result = query_graph(graph, "AssertionError", depth=2)
    assert result.found
    assert any(
        node.id == "file:tests/test_priority.py"
        for group in result.groups
        for node, _ in group.items
    )
    # Nothing recorded this link directly; it emerges from co-occurrence.
    assert any(node.id == "file:src/hooks/loader.py" for node, _ in result.second_hop)

    text = format_query_result(result)
    assert "raised in" in text


@pytest.mark.asyncio
async def test_hook_failure_never_blocks_a_turn(project: Path):
    """Even with an unusable payload the turn must proceed."""
    executor = _executor(project)
    result = await executor.execute(HookEvent.POST_TOOL_USE, {"garbage": object().__class__.__name__})
    assert result.blocked is False


@pytest.mark.asyncio
async def test_summary_reflects_captured_activity(project: Path):
    executor = _executor(project)
    assert format_graph_summary(project) is None

    await executor.execute(
        HookEvent.POST_TOOL_USE,
        _event(tool_input={"file_path": "src/hooks/loader.py"}, tool_output="class HookRegistry:\n    pass\n"),
    )

    summary = format_graph_summary(project)
    assert summary is not None
    assert summary.startswith("# Knowledge Graph")
    assert "hooks/loader.py" in summary
    assert "kg_query" in summary
