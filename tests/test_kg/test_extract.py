"""Tests for rule-based knowledge graph extraction.

Extraction is the surface where false positives get into the graph, so these tests
lean heavily on the rejection cases.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from openharness.kg.extract import (
    MAX_MENTIONED_FILES,
    MAX_OUTPUT_CHARS,
    extract_entities,
    normalize_path,
)

NOW = "2026-08-06T00:00:00Z"


def _payload(**overrides) -> dict:
    payload = {
        "tool_name": "file_read",
        "tool_input": {},
        "tool_output": "",
        "tool_is_error": False,
        "event": "post_tool_use",
    }
    payload.update(overrides)
    return payload


def _make(root: Path, relative: str, content: str = "x\n") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _ids(batch, node_type: str) -> set[str]:
    return {node.id for node in batch.nodes if node.type == node_type}


def test_direct_file_from_tool_input(tmp_path: Path):
    _make(tmp_path, "src/app.py")
    batch = extract_entities(
        _payload(tool_input={"file_path": "src/app.py"}), tmp_path, NOW
    )
    assert _ids(batch, "file") == {"file:src/app.py"}
    node = next(node for node in batch.nodes if node.type == "file")
    assert node.attrs["tools"] == {"file_read": 1}


def test_paths_inside_file_content_are_ignored(tmp_path: Path):
    """Regression: a comment referencing a real file must not create a node.

    Observed in real use — reading ``core/config.py`` created a node for
    ``app/auth.py`` because of the line::

        # invalidate every open session (see app/auth.py)

    The path is real, so the existence check cannot reject it. What disqualifies
    it is that ``read_file`` output is *content*, where a path is a reference in
    code or prose rather than a file the agent worked with.
    """
    _make(tmp_path, "core/config.py")
    _make(tmp_path, "app/auth.py")
    batch = extract_entities(
        _payload(
            tool_name="read_file",
            tool_input={"file_path": "core/config.py"},
            tool_output="# invalidate every open session (see app/auth.py)\ndef load_config():\n    pass\n",
        ),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "file") == {"file:core/config.py"}
    assert "function:load_config" in _ids(batch, "function"), "definitions still extract"


def test_bulk_listing_records_no_files(tmp_path: Path):
    """Regression: ``find``-style navigation must not populate the graph.

    Observed in real use — ``find . -name '*.py' | head -50`` produced 31 file
    nodes from an 8-event session, burying the three files actually read under
    entries like ``web/app.js`` that had nothing to do with the task.
    """
    listing = []
    for index in range(MAX_MENTIONED_FILES + 3):
        listing.append(_make(tmp_path, f"pkg/mod{index}.py").as_posix())
    batch = extract_entities(
        _payload(
            tool_name="bash",
            tool_input={"command": "find . -name '*.py'"},
            tool_output="\n".join(f"pkg/mod{i}.py" for i in range(MAX_MENTIONED_FILES + 3)),
        ),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "file") == set(), "a listing records nothing"


def test_narrow_search_still_records_files(tmp_path: Path):
    """A focused search is still evidence about the task."""
    _make(tmp_path, "core/rag.py")
    _make(tmp_path, "core/store.py")
    batch = extract_entities(
        _payload(
            tool_name="grep",
            tool_input={"pattern": "chunk"},
            tool_output="core/rag.py:1: chunk\ncore/store.py:2: chunk",
        ),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "file") == {"file:core/rag.py", "file:core/store.py"}


def test_exception_names_in_source_are_not_failures(tmp_path: Path):
    """Reading code containing ``raise ValueError`` records no error."""
    _make(tmp_path, "core/config.py")
    batch = extract_entities(
        _payload(
            tool_name="read_file",
            tool_input={"file_path": "core/config.py"},
            tool_output="def load():\n    raise ValueError('bad config')\n",
            tool_is_error=False,
        ),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "error") == set()


def test_content_tool_failures_still_record_errors(tmp_path: Path):
    """A read that genuinely fails is still a failure."""
    batch = extract_entities(
        _payload(
            tool_name="read_file",
            tool_input={"file_path": "missing.py"},
            tool_output="FileNotFoundError: no such file",
            tool_is_error=True,
        ),
        tmp_path,
        NOW,
    )
    assert "error:FileNotFoundError" in _ids(batch, "error")


def test_search_output_paths_are_still_extracted(tmp_path: Path):
    """Search and listing output enumerates real paths, so they must survive."""
    _make(tmp_path, "core/rag.py")
    batch = extract_entities(
        _payload(tool_name="grep", tool_input={"pattern": "chunk"}, tool_output="core/rag.py:12: chunk"),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "file") == {"file:core/rag.py"}


def test_failing_test_output_still_names_the_test_file(tmp_path: Path):
    """The most valuable link in the graph must survive the content-tool rule."""
    _make(tmp_path, "tests/test_thing.py")
    batch = extract_entities(
        _payload(
            tool_name="bash",
            tool_input={"command": "pytest"},
            tool_output="tests/test_thing.py::test_x FAILED\nE   AssertionError: nope",
            tool_is_error=True,
        ),
        tmp_path,
        NOW,
    )
    assert "file:tests/test_thing.py" in _ids(batch, "file")
    assert "error:AssertionError" in _ids(batch, "error")


def test_direct_files_are_separated_from_mentions(tmp_path: Path):
    """Only acted-on files may drive relations; mentions are nodes only.

    A ``bash`` listing names many files the agent never touched. Treating those
    as a working set produced a near-complete graph in real use.
    """
    _make(tmp_path, "src/app.py")
    _make(tmp_path, "src/other.py")
    _make(tmp_path, "src/third.py")
    batch = extract_entities(
        _payload(
            tool_name="bash",
            tool_input={"command": "ls src/"},
            tool_output="src/app.py\nsrc/other.py\nsrc/third.py\n",
        ),
        tmp_path,
        NOW,
    )
    assert len(_ids(batch, "file")) == 3, "all three should still become nodes"
    assert batch.direct_files == (), "a listing touches nothing directly"


def test_direct_files_are_reported_for_acted_on_paths(tmp_path: Path):
    """A search naming other files records them, but only the target is direct."""
    _make(tmp_path, "src/app.py")
    _make(tmp_path, "src/seen.py")
    batch = extract_entities(
        _payload(
            tool_name="grep",
            tool_input={"path": "src/app.py", "pattern": "x"},
            tool_output="src/seen.py:3: x\n",
        ),
        tmp_path,
        NOW,
    )
    assert batch.direct_files == ("file:src/app.py",)
    assert "file:src/seen.py" in _ids(batch, "file")


def test_absolute_input_path_is_relativized(tmp_path: Path):
    target = _make(tmp_path, "src/app.py")
    batch = extract_entities(
        _payload(tool_input={"file_path": str(target)}), tmp_path, NOW
    )
    assert _ids(batch, "file") == {"file:src/app.py"}


def test_python_definitions_produce_defines_edges(tmp_path: Path):
    _make(tmp_path, "src/app.py")
    output = "class HookRegistry:\n    def register(self):\n        pass\n\nasync def load_all():\n    pass\n"
    batch = extract_entities(
        _payload(tool_input={"file_path": "src/app.py"}, tool_output=output), tmp_path, NOW
    )
    assert _ids(batch, "function") == {
        "function:HookRegistry",
        "function:register",
        "function:load_all",
    }
    defines = {edge.dst for edge in batch.edges if edge.rel == "defines"}
    assert defines == _ids(batch, "function")
    assert all(edge.src == "file:src/app.py" for edge in batch.edges if edge.rel == "defines")


def test_typescript_definitions(tmp_path: Path):
    _make(tmp_path, "web/app.ts")
    output = "export function renderPage() {}\nconst buildRouter = (opts) => {}\n"
    batch = extract_entities(
        _payload(tool_input={"file_path": "web/app.ts"}, tool_output=output), tmp_path, NOW
    )
    assert _ids(batch, "function") == {"function:renderPage", "function:buildRouter"}


def test_generic_function_names_are_dropped(tmp_path: Path):
    _make(tmp_path, "src/app.py")
    output = "def get():\n    pass\ndef run():\n    pass\ndef to():\n    pass\ndef compute_totals():\n    pass\n"
    batch = extract_entities(
        _payload(tool_input={"file_path": "src/app.py"}, tool_output=output), tmp_path, NOW
    )
    assert _ids(batch, "function") == {"function:compute_totals"}


def test_dunder_names_are_dropped(tmp_path: Path):
    _make(tmp_path, "src/app.py")
    batch = extract_entities(
        _payload(tool_input={"file_path": "src/app.py"}, tool_output="def __init__(self):\n    pass\n"),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "function") == set()


def test_defines_edges_suppressed_when_multiple_files_targeted(tmp_path: Path):
    _make(tmp_path, "src/a.py")
    _make(tmp_path, "src/b.py")
    batch = extract_entities(
        _payload(
            tool_input={"file_path": "src/a.py", "path": "src/b.py"},
            tool_output="def compute_totals():\n    pass\n",
        ),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "function") == {"function:compute_totals"}
    assert [edge for edge in batch.edges if edge.rel == "defines"] == []


def test_pytest_failure_yields_error_and_raised_edge(tmp_path: Path):
    _make(tmp_path, "tests/test_priority.py")
    output = (
        "tests/test_priority.py::test_order FAILED\n"
        "E   AssertionError: assert 'a' == 'b'\n"
        "1 failed\n"
    )
    batch = extract_entities(
        _payload(tool_name="bash", tool_input={"command": "pytest -q"}, tool_output=output, tool_is_error=True),
        tmp_path,
        NOW,
    )
    assert "error:AssertionError" in _ids(batch, "error")
    assert any(
        edge.rel == "raised"
        and edge.src == "file:tests/test_priority.py"
        and edge.dst == "error:AssertionError"
        for edge in batch.edges
    )


def test_error_sample_is_captured(tmp_path: Path):
    batch = extract_entities(
        _payload(tool_name="bash", tool_output="E   TimeoutError: took too long", tool_is_error=True),
        tmp_path,
        NOW,
    )
    node = next(node for node in batch.nodes if node.type == "error")
    assert node.label == "TimeoutError"
    assert "took too long" in node.attrs["sample"]


def test_typescript_and_rust_error_codes(tmp_path: Path):
    ts = extract_entities(
        _payload(tool_name="bash", tool_output="app.ts(3,9): error TS2345: bad arg", tool_is_error=True),
        tmp_path,
        NOW,
    )
    assert "error:TS2345" in _ids(ts, "error")

    rust = extract_entities(
        _payload(tool_name="bash", tool_output="error[E0433]: failed to resolve", tool_is_error=True),
        tmp_path,
        NOW,
    )
    assert "error:E0433" in _ids(rust, "error")


def test_raised_edges_only_on_failure(tmp_path: Path):
    """A *successful* run naming an exception must not claim a failure occurred.

    Uses a search-class tool: for content tools the exception name is discarded
    outright (see ``test_exception_names_in_source_are_not_failures``), so this
    rule is only observable where the name survives extraction.
    """
    _make(tmp_path, "src/app.py")
    batch = extract_entities(
        _payload(
            tool_name="grep",
            tool_input={"pattern": "ValueError"},
            tool_output="src/app.py:12:    raise ValueError('nope')\n",
            tool_is_error=False,
        ),
        tmp_path,
        NOW,
    )
    assert "error:ValueError" in _ids(batch, "error")
    assert [edge for edge in batch.edges if edge.rel == "raised"] == []


def test_generic_exception_names_are_stoplisted(tmp_path: Path):
    batch = extract_entities(
        _payload(tool_name="bash", tool_output="Exception: boom", tool_is_error=True), tmp_path, NOW
    )
    assert _ids(batch, "error") == set()


def test_vendored_paths_are_rejected(tmp_path: Path):
    _make(tmp_path, "node_modules/react/index.js")
    _make(tmp_path, "src/app.py")
    batch = extract_entities(
        _payload(tool_output="node_modules/react/index.js and src/app.py", tool_name="grep"),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "file") == {"file:src/app.py"}


def test_nonexistent_paths_are_rejected(tmp_path: Path):
    """Prose mentioning a plausible path must not create a node."""
    batch = extract_entities(
        _payload(tool_output="See docs/imaginary/thing.py for details.", tool_name="grep"),
        tmp_path,
        NOW,
    )
    assert _ids(batch, "file") == set()


def test_paths_outside_cwd_are_rejected(tmp_path: Path):
    outside = tmp_path.parent / "outside_repo.py"
    outside.write_text("x\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    batch = extract_entities(
        _payload(tool_input={"file_path": str(outside)}), project, NOW
    )
    assert _ids(batch, "file") == set()


def test_unknown_extensions_are_rejected(tmp_path: Path):
    _make(tmp_path, "assets/logo.png")
    batch = extract_entities(
        _payload(tool_output="assets/logo.png", tool_name="grep"), tmp_path, NOW
    )
    assert _ids(batch, "file") == set()


def test_directories_are_rejected(tmp_path: Path):
    (tmp_path / "src" / "weird.py").mkdir(parents=True)
    batch = extract_entities(
        _payload(tool_output="src/weird.py", tool_name="grep"), tmp_path, NOW
    )
    assert _ids(batch, "file") == set()


def test_output_is_truncated(tmp_path: Path):
    _make(tmp_path, "src/late.py")
    padding = "x" * MAX_OUTPUT_CHARS
    batch = extract_entities(
        _payload(tool_output=padding + "\nsrc/late.py", tool_name="grep"), tmp_path, NOW
    )
    assert _ids(batch, "file") == set()


def test_skip_listed_tools_produce_nothing(tmp_path: Path):
    _make(tmp_path, "src/app.py")
    batch = extract_entities(
        _payload(tool_name="kg_query", tool_input={"file_path": "src/app.py"}), tmp_path, NOW
    )
    assert batch.is_empty


def test_decision_from_completed_todo(tmp_path: Path):
    batch = extract_entities(
        _payload(
            tool_name="todo_write",
            tool_input={"item": "Switch hook capture to a subprocess", "checked": True},
        ),
        tmp_path,
        NOW,
    )
    decisions = [node for node in batch.nodes if node.type == "decision"]
    assert len(decisions) == 1
    assert decisions[0].label == "Switch hook capture to a subprocess"
    assert decisions[0].attrs["source_tool"] == "todo_write"


def test_unchecked_todo_is_not_a_decision(tmp_path: Path):
    batch = extract_entities(
        _payload(tool_name="todo_write", tool_input={"item": "Maybe do this", "checked": False}),
        tmp_path,
        NOW,
    )
    assert [node for node in batch.nodes if node.type == "decision"] == []


@pytest.mark.parametrize(
    "command,expected",
    [
        ('git commit -m "fix: guard against empty graph"', "fix: guard against empty graph"),
        ("git commit --message='chore: bump deps'", "chore: bump deps"),
        ('git commit -m "subject line\n\nbody text"', "subject line"),
        ("git status", None),
        ("echo 'git commit -m unterminated", None),
    ],
)
def test_decision_from_git_commit(tmp_path: Path, command: str, expected: str | None):
    batch = extract_entities(
        _payload(tool_name="bash", tool_input={"command": command}), tmp_path, NOW
    )
    decisions = [node for node in batch.nodes if node.type == "decision"]
    if expected is None:
        assert decisions == []
    else:
        assert decisions[0].label == expected


def test_failed_commands_do_not_record_decisions(tmp_path: Path):
    batch = extract_entities(
        _payload(
            tool_name="bash",
            tool_input={"command": 'git commit -m "nope"'},
            tool_output="nothing to commit",
            tool_is_error=True,
        ),
        tmp_path,
        NOW,
    )
    assert [node for node in batch.nodes if node.type == "decision"] == []


def test_malformed_payloads_are_survivable(tmp_path: Path):
    assert extract_entities({}, tmp_path, NOW).is_empty
    assert extract_entities({"tool_name": ""}, tmp_path, NOW).is_empty
    assert extract_entities({"tool_name": "bash", "tool_input": "not-a-dict"}, tmp_path, NOW).is_empty
    assert extract_entities({"tool_name": "bash", "tool_output": None}, tmp_path, NOW).is_empty


def test_normalize_path_returns_posix_relative(tmp_path: Path):
    _make(tmp_path, "src/pkg/mod.py")
    assert normalize_path("./src/pkg/mod.py", tmp_path) == "src/pkg/mod.py"
    assert normalize_path("src/pkg/mod.py:42", tmp_path) is None
