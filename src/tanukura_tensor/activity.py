"""Last route decision and compile status, shared between processes via one small file.

The OpenAI bridge (and the CLI/MCP compile paths) call `record()`; the status service
reads it into every snapshot, which is how the drawer shows "route: cluster-pack …"
without the bridge and the monitor sharing memory. Atomic replace, last writer wins.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tanukura_tensor.config import Settings


def _file(settings: Settings) -> Path:
    return settings.state_dir / "activity.json"


def read(settings: Settings) -> dict:
    try:
        data = json.loads(_file(settings).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def record(settings: Settings, kind: str, **data) -> None:
    """kind = "route" | "compile"; never raises (telemetry must not break a request)."""
    try:
        cur = read(settings)
        cur[kind] = {"ts": time.time(), **data}
        p = _file(settings)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{kind}.tmp")
        tmp.write_text(json.dumps(cur, default=str), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass
