"""Start, stop and check tanukura-tensor's two local services, hidden, from Python.

    tanukura-tensor services ensure [--persistent]  # start what is missing, leave the rest alone
    tanukura-tensor services start [--status-only] [--persistent]
    tanukura-tensor services stop                    # only the PIDs recorded here, with children
    tanukura-tensor services restart | status

`ensure` is the one command callers use: it health-checks first, starts only what is
missing, and reports a port held by a stranger instead of killing it. Each service runs
this venv's own interpreter with no console window (Windows: `pythonw.exe`; elsewhere: a
new session), logs to `state/logs/<svc>.log` (one rotation at 5 MB), and records itself in
`state/run/<svc>.json` (pid, port, start time, version, mode).

Mode is who keeps the service alive: `clients` (started for Code Puppy; `clients.py` shuts
it down once the last window is gone) or `persistent` (`services start --persistent`, or a
logon service from `install.py --autostart`). It is passed to the child in its environment,
so the service never has to guess.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from tanukura_tensor import __version__, probes
from tanukura_tensor.config import Settings

SERVICES = ("serve-status", "serve-bridge")
SECTIONS = {"serve-status": "status", "serve-bridge": "bridge"}
"""Which `Settings` section holds each service's host and port."""
HEALTH_PATHS = {"serve-status": "/status", "serve-bridge": "/v1/models"}
LOG_MAX_BYTES = 5 * 1024 * 1024
IS_WINDOWS = os.name == "nt"
MODE_ENV = "TANUKURA_TENSOR_SERVICE_MODE"
MODES = ("clients", "persistent")

_WINDOWS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0) \
    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def _cfg(settings: Settings, svc: str):
    return getattr(settings, SECTIONS[svc])


def _url(settings: Settings, svc: str) -> str:
    c = _cfg(settings, svc)
    return f"http://{c.host}:{c.port}{HEALTH_PATHS[svc]}"


def healthy(settings: Settings, svc: str, *, timeout: float = 1.0) -> bool:
    """True when the service answers its own endpoint (`GET /status` or `GET /v1/models`)."""
    return probes.get_json(_url(settings, svc), timeout=timeout) is not None


def all_healthy(settings: Settings, *, timeout: float = 1.0) -> bool:
    """True when both services answer their own endpoints."""
    return all(healthy(settings, svc, timeout=timeout) for svc in SERVICES)


def launcher() -> str:
    """`pythonw.exe` beside this interpreter (no console at all), else this interpreter."""
    here = Path(sys.executable)
    if IS_WINDOWS:
        quiet = here.with_name("pythonw.exe")
        if quiet.is_file():
            return str(quiet)
    return str(here)


def alive(pid: int) -> bool:
    if IS_WINDOWS:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                             creationflags=_WINDOWS_FLAGS)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def log_path(settings: Settings, svc: str) -> Path:
    return settings.state_dir / "logs" / f"{svc}.log"


def _rotate(path: Path) -> None:
    """One old log is enough: past 5 MB, it becomes `<svc>.log.1`."""
    with contextlib.suppress(OSError):
        if path.stat().st_size > LOG_MAX_BYTES:
            path.replace(path.with_suffix(".log.1"))


def _run_file(settings: Settings, svc: str) -> Path:
    return settings.state_dir / "run" / f"{svc}.json"


def read_run(settings: Settings, svc: str) -> dict | None:
    """The recorded run file: `{pid, port, started, version, mode}`, or None."""
    try:
        return json.loads(_run_file(settings, svc).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_run(settings: Settings, svc: str, *, pid: int, mode: str) -> None:
    f = _run_file(settings, svc)
    f.parent.mkdir(parents=True, exist_ok=True)
    c = _cfg(settings, svc)
    f.write_text(json.dumps({"pid": pid, "port": c.port, "started": time.time(),
                             "version": __version__, "mode": mode}, indent=2), encoding="utf-8")


def clear_run(settings: Settings, svc: str) -> None:
    _run_file(settings, svc).unlink(missing_ok=True)


def _recorded(settings: Settings, svc: str) -> int | None:
    """The recorded PID while it is alive; a stale run file (dead PID) is cleared here."""
    run = read_run(settings, svc) or {}
    pid = run.get("pid")
    if isinstance(pid, int) and alive(pid):
        return pid
    if run:
        clear_run(settings, svc)
    return None


def status(settings: Settings) -> dict[str, int | None]:
    """{service: pid while it runs, else None}."""
    return {svc: _recorded(settings, svc) for svc in SERVICES}


def _spawn(settings: Settings, svc: str, *, mode: str) -> int:
    logs = settings.state_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = log_path(settings, svc)
    _rotate(log)
    kw: dict = {"creationflags": _WINDOWS_FLAGS} if IS_WINDOWS else {"start_new_session": True}
    with log.open("ab") as out:
        p = subprocess.Popen([launcher(), "-m", "tanukura_tensor.cli", svc], cwd=settings.base_dir,
                             stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, close_fds=True,
                             env=os.environ | {MODE_ENV: mode}, **kw)
    _write_run(settings, svc, pid=p.pid, mode=mode)
    return p.pid


def _signal(pid: int, *, force: bool) -> None:
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", *(["/F"] if force else [])], capture_output=True,
                       creationflags=_WINDOWS_FLAGS)
    else:
        os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)  # start_new_session: pgid == pid


def stop_one(settings: Settings, svc: str, *, grace_s: float = 5.0) -> str | None:
    """Graceful terminate, `grace_s` to bow out, then a kill. Only the recorded PID and its children."""
    pid = (read_run(settings, svc) or {}).get("pid")
    stopped = None
    if isinstance(pid, int) and alive(pid):
        _signal(pid, force=False)
        deadline = time.monotonic() + grace_s
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.5)
        if alive(pid):
            _signal(pid, force=True)
        stopped = f"stopped (pid {pid})"
    clear_run(settings, svc)
    return stopped


def stop(settings: Settings) -> dict[str, str]:
    out = {}
    for svc in SERVICES:
        if stopped := stop_one(settings, svc):
            out[svc] = stopped
    return out


def _wait_healthy(settings: Settings, svc: str, timeout: float) -> bool:
    """Poll the service's own endpoint until it answers, or `timeout` runs out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if healthy(settings, svc):
            return True
        time.sleep(0.25)
    return healthy(settings, svc)


def ensure(settings: Settings, *, persistent: bool = False, timeout: float = 10.0,
           only: tuple[str, ...] = SERVICES) -> dict[str, dict]:
    """Idempotent: `{name: {pid, port, healthy, started_now}}`, plus `error` when it could not.

    A healthy service is left alone (whoever started it keeps it). A free port gets a hidden
    service, waited for up to `timeout`. A port held by something that is not ours is a
    conflict: nothing is started and nothing is killed.
    """
    mode = "persistent" if persistent else "clients"
    out: dict[str, dict] = {}
    for svc in only:
        c = _cfg(settings, svc)
        entry: dict = {"pid": None, "port": c.port, "healthy": False, "started_now": False}
        if healthy(settings, svc):
            entry |= {"pid": _recorded(settings, svc), "healthy": True}
        elif probes.port_listening(c.host, c.port):
            entry["error"] = f"port {c.port} is held by another process"
        else:
            entry["pid"] = _spawn(settings, svc, mode=mode)
            entry["started_now"] = True
            entry["healthy"] = _wait_healthy(settings, svc, timeout)
            if not entry["healthy"]:
                entry["error"] = f"not healthy after {timeout:g} s · log: {log_path(settings, svc)}"
        out[svc] = entry
    return out


def _phrase(svc: str, entry: dict) -> str:
    if entry.get("error"):
        return entry["error"]
    if entry["started_now"]:
        return f"started (pid {entry['pid']})" if entry["healthy"] else f"starting (pid {entry['pid']})"
    return f"already running (pid {entry['pid']})" if entry["pid"] else "already healthy"


def start(settings: Settings, *, status_only: bool = False, persistent: bool = False,
          timeout: float = 10.0) -> dict[str, str]:
    """The same work as `ensure`, worded for the console."""
    only = SERVICES[:1] if status_only else SERVICES
    return {svc: _phrase(svc, e) for svc, e in ensure(settings, persistent=persistent, timeout=timeout, only=only).items()}


def mode_of(settings: Settings) -> str:
    """Who keeps this process alive: `persistent` (logon service, `--persistent`) or `clients`."""
    env = os.environ.get(MODE_ENV, "").strip()
    if env in MODES:
        return env
    for svc in SERVICES:
        recorded = (read_run(settings, svc) or {}).get("mode")
        if recorded in MODES:
            return recorded
    return "clients"


def drain_on_terminate(srv, drain_s: float = 0.0) -> None:
    """SIGTERM / SIGINT / CTRL_BREAK: let in-flight work finish, then let `serve_forever` return.

    A signal handler runs on the thread that is inside `serve_forever`, and `shutdown()`
    waits for that loop, so the bow-out happens on its own thread.
    """

    def handler(*_a):
        def bow_out():
            drain = getattr(srv, "drain", None)
            if drain is not None:
                drain(drain_s)
            srv.shutdown()

        threading.Thread(target=bow_out, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)
