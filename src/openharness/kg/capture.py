"""PostToolUse hook entry point for knowledge graph capture.

Registered as a ``command`` hook and invoked once per tool call::

    python -m openharness.kg.capture

The payload arrives as JSON in ``OPENHARNESS_HOOK_PAYLOAD``, which
:class:`openharness.hooks.executor.HookExecutor` sets for every command hook.

This process must never fail loudly. A regex bug in extraction, a full disk, or a
lock timeout has to degrade to "no graph update", not to a broken agent turn — so
``main`` swallows everything and always exits 0. Set ``OPENHARNESS_KG_DEBUG=1`` to
surface tracebacks while developing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ENV_PAYLOAD = "OPENHARNESS_HOOK_PAYLOAD"
ENV_DEBUG = "OPENHARNESS_KG_DEBUG"


def read_payload(environ: dict[str, str] | None = None) -> dict[str, Any] | None:
    """Return the hook payload from the environment, or ``None`` when unusable."""
    source = environ if environ is not None else os.environ
    raw = source.get(ENV_PAYLOAD)
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def main(argv: list[str] | None = None) -> int:
    """Ingest one tool event into the project knowledge graph."""
    del argv
    payload = read_payload()
    if payload is None:
        return 0

    try:
        from openharness.kg.store import ingest_event

        ingest_event(Path.cwd(), payload)
    except Exception:  # noqa: BLE001 - capture must never break the agent loop
        if os.environ.get(ENV_DEBUG):
            import traceback

            traceback.print_exc(file=sys.stderr)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
