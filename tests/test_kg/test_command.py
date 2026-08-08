"""Tests for the /kg slash command."""

from __future__ import annotations

from pathlib import Path

import pytest

from openharness.commands.registry import CommandContext, create_default_command_registry
from openharness.config.settings import load_settings
from openharness.engine.query_engine import QueryEngine
from openharness.hooks.events import HookEvent
from openharness.kg import graph_path, ingest_event
from openharness.permissions import PermissionChecker
from openharness.tools import create_default_tool_registry


class _FakeApiClient:
    async def stream_message(self, request):  # pragma: no cover - defensive
        del request
        raise AssertionError("command tests must not reach the API")


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENHARNESS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENHARNESS_CONFIG_DIR", str(tmp_path / "config"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def compute_totals():\n    pass\n", encoding="utf-8")
    return root


def _context(project: Path) -> CommandContext:
    tool_registry = create_default_tool_registry()
    return CommandContext(
        engine=QueryEngine(
            api_client=_FakeApiClient(),
            tool_registry=tool_registry,
            permission_checker=PermissionChecker(load_settings().permission),
            cwd=project,
            model="claude-test",
            system_prompt="system",
        ),
        cwd=str(project),
        tool_registry=tool_registry,
    )


async def _run(project: Path, raw: str) -> str:
    registry = create_default_command_registry()
    found = registry.lookup(raw)
    assert found is not None, f"{raw} did not resolve to a command"
    command, args = found
    result = await command.handler(args, _context(project))
    return result.message or ""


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


def test_command_is_registered():
    registry = create_default_command_registry()
    assert registry.lookup("/kg src/app.py") is not None
    assert any(command.name == "kg" for command in registry.list_commands())


@pytest.mark.asyncio
async def test_bare_command_shows_location_and_usage(project: Path):
    message = await _run(project, "/kg")
    assert str(graph_path(project)) in message
    assert "/kg init" in message


@pytest.mark.asyncio
async def test_query_returns_neighbours(project: Path):
    _seed(project)
    message = await _run(project, "/kg app.py")
    assert "file:src/app.py" in message
    assert "compute_totals" in message


@pytest.mark.asyncio
async def test_query_miss_is_graceful(project: Path):
    _seed(project)
    message = await _run(project, "/kg nothing-like-this-zzz")
    assert "No knowledge graph entry" in message


@pytest.mark.asyncio
async def test_list_all_entities(project: Path):
    _seed(project)
    message = await _run(project, "/kg list")
    assert "src/app.py" in message
    assert "compute_totals" in message


@pytest.mark.asyncio
async def test_list_filters_by_type(project: Path):
    """The question that motivated this: 'which error is that one error?'"""
    ingest_event(
        project,
        {
            "tool_name": "bash",
            "tool_input": {"command": "pytest"},
            "tool_output": "E   ValueError: bad input",
            "tool_is_error": True,
        },
    )
    message = await _run(project, "/kg list error")
    assert "ValueError" in message
    assert "bad input" in message, "the sample should be shown"
    assert "app.py" not in message, "files must be filtered out"


@pytest.mark.asyncio
async def test_list_accepts_plural_type(project: Path):
    _seed(project)
    message = await _run(project, "/kg list files")
    assert "src/app.py" in message


@pytest.mark.asyncio
async def test_list_rejects_unknown_type(project: Path):
    _seed(project)
    message = await _run(project, "/kg list bananas")
    assert "Unknown entity type" in message


@pytest.mark.asyncio
async def test_list_on_empty_graph(project: Path):
    message = await _run(project, "/kg list")
    assert "empty" in message


@pytest.mark.asyncio
async def test_stats_on_empty_graph(project: Path):
    message = await _run(project, "/kg stats")
    assert "empty" in message


@pytest.mark.asyncio
async def test_stats_reports_counts(project: Path):
    _seed(project)
    message = await _run(project, "/kg stats")
    assert "events ingested : 1" in message
    assert "file 1" in message
    assert "function 1" in message


@pytest.mark.asyncio
async def test_init_registers_the_hook(project: Path):
    message = await _run(project, "/kg init")
    assert "Registered" in message

    hooks = load_settings().hooks[HookEvent.POST_TOOL_USE.value]
    capture_hooks = [hook for hook in hooks if "openharness.kg.capture" in getattr(hook, "command", "")]
    assert len(capture_hooks) == 1
    assert capture_hooks[0].block_on_failure is False


@pytest.mark.asyncio
async def test_init_pins_an_absolute_interpreter(project: Path):
    """A bare ``python`` is not resolvable in every shell.

    Hooks run in a fresh shell whose PATH may lack ``python`` entirely (macOS
    ships only ``python3``). Because capture is deliberately non-blocking, that
    failure is silent — the graph simply never fills — so the command must name
    the interpreter by absolute path.
    """
    import shlex
    import sys

    await _run(project, "/kg init")

    hooks = load_settings().hooks[HookEvent.POST_TOOL_USE.value]
    command = next(h.command for h in hooks if "openharness.kg.capture" in h.command)
    executable = shlex.split(command)[0]

    assert Path(executable).is_absolute(), f"interpreter must be absolute, got {executable!r}"
    assert Path(executable).exists(), f"interpreter does not exist: {executable!r}"
    assert executable == sys.executable


@pytest.mark.asyncio
async def test_init_is_idempotent(project: Path):
    await _run(project, "/kg init")
    message = await _run(project, "/kg init")
    assert "already configured" in message

    hooks = load_settings().hooks[HookEvent.POST_TOOL_USE.value]
    assert len([h for h in hooks if "openharness.kg.capture" in getattr(h, "command", "")]) == 1


@pytest.mark.asyncio
async def test_init_preserves_existing_hooks(project: Path):
    from openharness.config.settings import save_settings
    from openharness.hooks.schemas import CommandHookDefinition

    settings = load_settings()
    settings.hooks[HookEvent.POST_TOOL_USE.value] = [CommandHookDefinition(command="echo existing")]
    save_settings(settings)

    await _run(project, "/kg init")

    commands = [
        getattr(hook, "command", "")
        for hook in load_settings().hooks[HookEvent.POST_TOOL_USE.value]
    ]
    assert "echo existing" in commands
    assert any("openharness.kg.capture" in command for command in commands)


@pytest.mark.asyncio
async def test_reset_requires_confirmation(project: Path):
    _seed(project)
    message = await _run(project, "/kg reset")
    assert "--yes" in message
    assert graph_path(project).exists()

    message = await _run(project, "/kg reset --yes")
    assert "deleted" in message
    assert not graph_path(project).exists()


@pytest.mark.asyncio
async def test_prune_reports_no_change_when_under_caps(project: Path):
    _seed(project)
    message = await _run(project, "/kg prune")
    assert "Nothing to prune" in message
