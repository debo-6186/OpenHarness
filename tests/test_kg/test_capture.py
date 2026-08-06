"""Tests for the PostToolUse capture entry point.

The governing requirement is that ``main`` never fails: a bug here must degrade to
"no graph update", never to a broken agent turn.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openharness.kg import capture
from openharness.kg.store import graph_path, load_graph


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENHARNESS_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def compute_totals():\n    pass\n", encoding="utf-8")
    monkeypatch.chdir(root)
    return root


def _payload(**overrides) -> str:
    payload = {
        "tool_name": "file_read",
        "tool_input": {"file_path": "src/app.py"},
        "tool_output": "def compute_totals():\n    pass\n",
        "tool_is_error": False,
        "event": "post_tool_use",
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_capture_ingests_event(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(capture.ENV_PAYLOAD, _payload())
    assert capture.main() == 0

    graph = load_graph(project)
    assert "file:src/app.py" in graph.nodes
    assert "function:compute_totals" in graph.nodes


def test_missing_payload_is_a_no_op(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(capture.ENV_PAYLOAD, raising=False)
    assert capture.main() == 0
    assert not graph_path(project).exists()


def test_malformed_payload_is_a_no_op(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(capture.ENV_PAYLOAD, "{not json")
    assert capture.main() == 0
    assert not graph_path(project).exists()


def test_non_object_payload_is_a_no_op(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(capture.ENV_PAYLOAD, json.dumps(["a", "list"]))
    assert capture.main() == 0
    assert not graph_path(project).exists()


def test_ingest_failure_never_propagates(project: Path, monkeypatch: pytest.MonkeyPatch):
    """A crash anywhere downstream must still exit 0."""
    monkeypatch.setenv(capture.ENV_PAYLOAD, _payload())

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated extraction bug")

    monkeypatch.setattr("openharness.kg.store.ingest_event", _boom)
    assert capture.main() == 0


def test_read_payload_accepts_injected_environ():
    assert capture.read_payload({capture.ENV_PAYLOAD: '{"tool_name": "bash"}'}) == {
        "tool_name": "bash"
    }
    assert capture.read_payload({}) is None


def test_module_runs_as_subprocess(project: Path, tmp_path: Path):
    """The hook invokes this as ``python -m openharness.kg.capture``."""
    env = {
        **os.environ,
        "OPENHARNESS_DATA_DIR": str(tmp_path / "data"),
        capture.ENV_PAYLOAD: _payload(),
    }
    completed = subprocess.run(
        [sys.executable, "-m", "openharness.kg.capture"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "file:src/app.py" in load_graph(project).nodes
