"""Rule-based entity extraction from tool events.

Every function here is pure apart from a single ``Path.exists`` check per candidate
path, which is what keeps false positives out of the graph. No model calls, no
tokens, no network — extraction runs after every tool call and must stay cheap and
deterministic.

The input is the ``post_tool_use`` payload assembled in
:mod:`openharness.engine.query`::

    {"tool_name", "tool_input", "tool_output", "tool_is_error", "event"}
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

from openharness.kg.types import Edge, ExtractedBatch, Node, node_id

#: Outputs are truncated before any regex runs, bounding worst-case latency.
MAX_OUTPUT_CHARS = 20_000

#: An event naming more files than this is *navigation*, not work.
#:
#: ``find . -name '*.py' | head -50`` or a broad ``grep`` enumerates the repo; it
#: says nothing about what the agent is doing. Recording those paths inflated a
#: real graph to 31 file nodes from 8 events, burying the three files actually
#: read under entries like ``web/app.js`` and ``core/__init__.py``. Such events
#: are dropped entirely rather than merely denied edges: a node that no one
#: touched still pollutes ``/kg stats``, ``/kg list``, and the session summary.
MAX_MENTIONED_FILES = 5

#: Tools whose events carry no useful entities, or which would make the graph
#: observe its own reads.
SKIP_TOOLS: frozenset[str] = frozenset(
    {"kg_query", "sleep", "ask_user_question", "brief", "tool_search"}
)

#: Directory names that never contain project source worth remembering.
DENY_DIR_PARTS: frozenset[str] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        "venv",
    }
)

FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".c", ".cfg", ".cjs", ".cpp", ".cs", ".css", ".go", ".h", ".hpp", ".ini",
        ".java", ".js", ".json", ".jsx", ".kt", ".lua", ".md", ".mjs", ".php",
        ".pl", ".py", ".pyi", ".rb", ".rs", ".scala", ".sh", ".sql", ".swift",
        ".toml", ".ts", ".tsx", ".txt", ".vue", ".yaml", ".yml",
    }
)

#: Names too generic to be worth a node of their own.
FUNCTION_STOPLIST: frozenset[str] = frozenset(
    {
        "add", "call", "del", "enter", "eq", "exit", "get", "init", "len", "main",
        "new", "repr", "run", "set", "str", "test", "to", "of", "setup", "teardown",
    }
)

#: Exception names that carry no information about *this* project.
ERROR_STOPLIST: frozenset[str] = frozenset(
    {"BaseException", "Exception", "StandardError", "GeneratorExit"}
)

#: Tool-input keys that name the file a tool acted on directly.
DIRECT_PATH_KEYS: tuple[str, ...] = ("file_path", "notebook_path", "path")

#: Tools whose output is *file content* rather than a list of paths.
#:
#: A path appearing inside file content is a reference in code or prose — an
#: import, or a comment like ``# see app/auth.py`` — not a file the agent worked
#: with. Such paths pass the existence check (they are real files), so nothing
#: else filters them out, and in real use they polluted the graph with entries
#: nobody had touched. The file the tool acted on is already captured from
#: ``tool_input``, so skipping output paths here loses nothing.
CONTENT_TOOLS: frozenset[str] = frozenset(
    {"read_file", "write_file", "edit_file", "notebook_edit", "file_read", "file_write", "file_edit"}
)

_FILE_PATH_RE = re.compile(
    r"""(?:^|[\s"'`(\[<|])                # a boundary, not a path character
        ((?:\.{0,2}/)?                     # optional ./ or ../ prefix
         (?:[\w.@-]+/)+                    # at least one directory segment
         [\w.@-]+                          # the file stem
         \.(?:[A-Za-z0-9]{1,5}))           # the extension
    """,
    re.VERBOSE,
)

_PY_DEF_RE = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)", re.MULTILINE)
_PY_CLASS_RE = re.compile(r"^[ \t]*class[ \t]+(\w+)", re.MULTILINE)
_JS_FUNCTION_RE = re.compile(r"(?:^|[\s;])(?:export\s+)?(?:async\s+)?function\s+(\w+)")
_JS_ARROW_RE = re.compile(
    r"(?:^|[\s;])(?:export\s+)?(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"
)
_GO_FUNC_RE = re.compile(r"^func\s+(?:\([^)]*\)\s*)?(\w+)", re.MULTILINE)
_RUST_FN_RE = re.compile(r"^[ \t]*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)", re.MULTILINE)

#: High-confidence error markers, each paired with the line it appeared on.
_PYTEST_ERROR_RE = re.compile(r"^E\s+(?:[\w.]+\.)?(\w+(?:Error|Exception|Failure))\b.*", re.MULTILINE)
_TRACEBACK_ERROR_RE = re.compile(
    r"^(?:[\w.]+\.)?(\w+(?:Error|Exception|Failure))\s*:\s*.*", re.MULTILINE
)
_TS_ERROR_RE = re.compile(r"\berror\s+(TS\d{3,5})\b.*")
_RUST_ERROR_RE = re.compile(r"\berror\[(E\d{3,4})\].*")
#: Low-confidence fallback: any CamelCase name ending in Error/Exception/Failure.
_LOOSE_ERROR_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]{2,}(?:Error|Exception|Failure))\b")

_LANGUAGE_RES: dict[str, tuple[re.Pattern[str], ...]] = {
    "python": (_PY_DEF_RE, _PY_CLASS_RE),
    "javascript": (_JS_FUNCTION_RE, _JS_ARROW_RE),
    "go": (_GO_FUNC_RE,),
    "rust": (_RUST_FN_RE,),
}

_SUFFIX_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "javascript",
    ".tsx": "javascript",
    ".vue": "javascript",
    ".go": "go",
    ".rs": "rust",
}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def extract_entities(payload: dict[str, Any], cwd: Path, now: str) -> ExtractedBatch:
    """Pull nodes and edges out of a single ``post_tool_use`` payload."""
    if not isinstance(payload, dict):
        return ExtractedBatch()

    tool_name = str(payload.get("tool_name") or "").strip()
    if not tool_name or tool_name in SKIP_TOOLS:
        return ExtractedBatch()

    raw_input = payload.get("tool_input")
    tool_input: dict[str, Any] = raw_input if isinstance(raw_input, dict) else {}
    output = _as_text(payload.get("tool_output"))[:MAX_OUTPUT_CHARS]
    is_error = bool(payload.get("tool_is_error"))

    nodes: list[Node] = []
    edges: list[Edge] = []

    direct_files = _direct_files(tool_input, cwd)
    mentioned_files = (
        []
        if tool_name in CONTENT_TOOLS
        else [path for path in _mentioned_files(output, cwd) if path not in direct_files]
    )
    if len(mentioned_files) > MAX_MENTIONED_FILES:
        mentioned_files = []

    for relative in direct_files:
        nodes.append(
            Node(
                id=node_id("file", relative),
                type="file",
                label=relative,
                first_seen=now,
                last_seen=now,
                attrs={"tools": {tool_name: 1}},
            )
        )
    for relative in mentioned_files:
        nodes.append(
            Node(
                id=node_id("file", relative),
                type="file",
                label=relative,
                first_seen=now,
                last_seen=now,
                attrs={"mentions": {tool_name: 1}},
            )
        )

    # Attribute definitions only when the event targeted exactly one file;
    # otherwise (grep across a tree, say) the mapping would be a guess.
    define_target = direct_files[0] if len(direct_files) == 1 else None
    language = _language_for(define_target) if define_target else None
    for name in _extract_functions(output, language):
        function_id = node_id("function", name)
        attrs: dict[str, Any] = {}
        if define_target:
            attrs["defined_in"] = [define_target]
        nodes.append(
            Node(id=function_id, type="function", label=name, first_seen=now, last_seen=now, attrs=attrs)
        )
        if define_target:
            edges.append(
                Edge(src=node_id("file", define_target), rel="defines", dst=function_id, last_seen=now)
            )

    # An exception name in the output of a *successful* content tool is source
    # code — a ``raise ValueError(...)`` or an ``except`` clause — not a failure
    # that happened. Same class of false positive as a path in a comment.
    errors = [] if (tool_name in CONTENT_TOOLS and not is_error) else _extract_errors(output)

    all_files = [*direct_files, *mentioned_files]
    for name, sample in errors:
        error_node = node_id("error", name)
        nodes.append(
            Node(
                id=error_node,
                type="error",
                label=name,
                first_seen=now,
                last_seen=now,
                attrs={"sample": sample} if sample else {},
            )
        )
        # Only claim a file/error relation when the tool actually failed. On a
        # successful run the name is far more likely to be a mention in source.
        if is_error:
            for relative in all_files:
                edges.append(
                    Edge(
                        src=node_id("file", relative),
                        rel="raised",
                        dst=error_node,
                        last_seen=now,
                    )
                )

    decision = _extract_decision(tool_name, tool_input, is_error)
    if decision is not None:
        slug, label, source = decision
        nodes.append(
            Node(
                id=node_id("decision", slug),
                type="decision",
                label=label,
                first_seen=now,
                last_seen=now,
                attrs={"source_tool": source},
            )
        )

    return ExtractedBatch(
        nodes=tuple(nodes),
        edges=tuple(edges),
        direct_files=tuple(node_id("file", relative) for relative in direct_files),
    )


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _direct_files(tool_input: dict[str, Any], cwd: Path) -> list[str]:
    """Return files the tool acted on, taken from well-known input keys."""
    found: list[str] = []
    for key in DIRECT_PATH_KEYS:
        raw = tool_input.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        relative = normalize_path(raw, cwd)
        if relative and relative not in found:
            found.append(relative)
    return found


def _mentioned_files(output: str, cwd: Path) -> list[str]:
    """Return project files named anywhere in the tool output."""
    found: list[str] = []
    for match in _FILE_PATH_RE.finditer(output):
        relative = normalize_path(match.group(1), cwd)
        if relative and relative not in found:
            found.append(relative)
    return found


def normalize_path(raw: str, cwd: Path) -> str | None:
    """Return ``raw`` as a repo-relative path, or ``None`` when uninteresting.

    Rejects vendored/generated directories, unknown extensions, anything outside
    ``cwd``, and — critically — anything that does not exist on disk. That last
    check is what stops prose like "see foo/bar.py" from becoming a node.
    """
    candidate = raw.strip().strip("\"'`,;:")
    if not candidate:
        return None

    path = Path(candidate)
    if path.suffix.lower() not in FILE_EXTENSIONS:
        return None
    if any(part in DENY_DIR_PARTS for part in path.parts):
        return None

    try:
        resolved = path if path.is_absolute() else (cwd / path)
        resolved = resolved.resolve()
        base = cwd.resolve()
    except (OSError, ValueError, RuntimeError):
        return None

    try:
        relative = resolved.relative_to(base)
    except ValueError:
        return None
    if any(part in DENY_DIR_PARTS for part in relative.parts):
        return None
    if not resolved.is_file():
        return None
    return relative.as_posix()


def _language_for(relative: str) -> str | None:
    return _SUFFIX_LANGUAGE.get(Path(relative).suffix.lower())


def _extract_functions(output: str, language: str | None) -> list[str]:
    """Return function and class names defined in the output."""
    patterns: tuple[re.Pattern[str], ...]
    if language and language in _LANGUAGE_RES:
        patterns = _LANGUAGE_RES[language]
    else:
        patterns = tuple(pattern for group in _LANGUAGE_RES.values() for pattern in group)

    names: list[str] = []
    for pattern in patterns:
        for match in pattern.finditer(output):
            name = match.group(1)
            if _is_useful_function(name) and name not in names:
                names.append(name)
    return names


def _is_useful_function(name: str) -> bool:
    if len(name) < 3 or name.startswith("__"):
        return False
    return name.lower() not in FUNCTION_STOPLIST


def _extract_errors(output: str) -> list[tuple[str, str]]:
    """Return ``(error_name, sample_line)`` pairs, highest confidence first."""
    found: dict[str, str] = {}

    for pattern in (_PYTEST_ERROR_RE, _TRACEBACK_ERROR_RE, _TS_ERROR_RE, _RUST_ERROR_RE):
        for match in pattern.finditer(output):
            name = match.group(1)
            if name in ERROR_STOPLIST:
                continue
            found.setdefault(name, match.group(0).strip()[:200])

    for match in _LOOSE_ERROR_RE.finditer(output):
        name = match.group(1)
        if name in ERROR_STOPLIST:
            continue
        found.setdefault(name, "")

    return list(found.items())


def _extract_decision(
    tool_name: str,
    tool_input: dict[str, Any],
    is_error: bool,
) -> tuple[str, str, str] | None:
    """Return ``(slug, label, source_tool)`` for a recorded decision, if any.

    Two sources exist in this codebase. ``exit_plan_mode`` and ``enter_plan_mode``
    carry no arguments here, so neither can supply plan text.
    """
    if is_error:
        return None

    if tool_name == "todo_write" and bool(tool_input.get("checked")):
        item = str(tool_input.get("item") or "").strip()
        if item:
            return _slugify(item), _clip(item), "todo_write"
        return None

    if tool_name == "bash":
        subject = _git_commit_subject(str(tool_input.get("command") or ""))
        if subject:
            return _slugify(subject), _clip(subject), "git_commit"

    return None


def _git_commit_subject(command: str) -> str | None:
    """Return the subject line of a ``git commit -m`` invocation, if present."""
    if "git" not in command or "commit" not in command:
        return None
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    for index, token in enumerate(tokens):
        if token in {"-m", "--message"} and index + 1 < len(tokens):
            subject = tokens[index + 1].strip().splitlines()
            return subject[0].strip() if subject and subject[0].strip() else None
        if token.startswith("--message="):
            value = token.split("=", 1)[1].strip()
            return value.splitlines()[0].strip() or None
    return None


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug[:60] or "decision"


def _clip(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"
