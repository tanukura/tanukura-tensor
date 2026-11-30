"""Start, stop and check tanukura-tensor's two local services, hidden, from Python.

    tanukura-tensor services start [--status-only]   # serve-status (+ serve-bridge)
    tanukura-tensor services stop                     # only the PIDs recorded here, with children
    tanukura-tensor services restart | status

Each service runs this venv's own console script with no console window (Windows:
CREATE_NO_WINDOW, detached; elsewhere: a new session), logs to `state/logs/<svc>.log`, and
records its PID in `state/pids/<svc>.pid`. Stop ends exactly those PIDs and their
children (the status monitor's ssh agents go with it) and nothing else.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from tanukura_tensor.config import Settings

SERVICES = ("serve-status", "serve-bridge")
IS_WINDOWS = os.name == "nt"


def _exe() -> str:
    """This interpreter's `tanukura-tensor` script, so the services run the same install."""
    name = "tanukura-tensor.exe" if IS_WINDOWS else "tanukura-tensor"
    here = Path(sys.executable).parent / name
    return str(here) if here.exists() else (shutil.which("tanukura-tensor") or name)


def _alive(pid: int) -> bool:
    if IS_WINDOWS:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _pid_file(settings: Settings, svc: str) -> Path:
    return settings.state_dir / "pids" / f"{svc}.pid"


def _recorded(settings: Settings, svc: str) -> int | None:
    try:
        return int(_pid_file(settings, svc).read_text().strip())
    except (OSError, ValueError):
        return None


def status(settings: Settings) -> dict[str, int | None]:
    """{service: pid while it runs, else None}."""
    return {svc: pid if (pid := _recorded(settings, svc)) and _alive(pid) else None for svc in SERVICES}


def start(settings: Settings, *, status_only: bool = False) -> dict[str, str]:
    logs = settings.state_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (settings.state_dir / "pids").mkdir(parents=True, exist_ok=True)
    running, out = status(settings), {}
    for svc in SERVICES[:1] if status_only else SERVICES:
        if running[svc]:
            out[svc] = f"already running (pid {running[svc]})"
            continue
        log = (logs / f"{svc}.log").open("ab")
        kw: dict = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NEW_PROCESS_GROUP} if IS_WINDOWS else {"start_new_session": True}
        p = subprocess.Popen([_exe(), svc], cwd=settings.base_dir, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, **kw)
        _pid_file(settings, svc).write_text(str(p.pid))
        out[svc] = f"started (pid {p.pid})"
    return out


def stop(settings: Settings) -> dict[str, str]:
    out = {}
    for svc in SERVICES:
        pid = _recorded(settings, svc)
        if pid and _alive(pid):
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(pid, signal.SIGTERM)
            out[svc] = f"stopped (pid {pid})"
        _pid_file(settings, svc).unlink(missing_ok=True)
    return out
