"""Start, stop and check tanukura-tensor's two local services, hidden, from Python.

    tanukura-tensor services ensure [--persistent]  # start what is missing, leave the rest alone
    tanukura-tensor services start [--status-only] [--persistent]
    tanukura-tensor services stop                    # only the PIDs recorded here, with children
    tanukura-tensor services restart | status
    tanukura-tensor services unit start|stop|status --target spark-a [--unit easel-comfyui.service]

`ensure` is the one command callers use: it health-checks first, starts only what is
missing, and reports a port held by a stranger instead of killing it. Each service runs
this venv's own interpreter with no console window (Windows: `pythonw.exe`; elsewhere: a
new session), logs to `state/logs/<svc>.log` (one rotation at 5 MB), and records itself in
`state/run/<svc>.json` (pid, port, start time, version, mode).

`unit` is the only way anything starts or stops a Spark-side unit: the registry in `UNITS`
is what may be named, and it does not contain the TensorFold/DeepSeek engine.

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
import urllib.request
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

UNITS: dict[str, str] = {"easel-comfyui.service": "ComfyUI's own user unit on a GB10 Spark"}
"""The Spark-side units this supervisor may start or stop — and nothing else.

The TensorFold / DeepSeek engine (container dsv41-1017-exl3-tf, API :8888, NCCL ports) is
deliberately absent: it is somebody else's process, and no code path here may name it. A
unit missing from this table is refused before any ssh is opened, so a typo in a config
cannot stop the engine.

Easel asks for a unit through this module instead of running `systemctl` itself. That is
what keeps the idle gate and the start in one place: a caller that could ssh and start a
unit on its own could start one on a node the gate had just called busy.
"""

UNIT_ACTIONS = ("start", "stop", "status")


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
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_WINDOWS_FLAGS,
        )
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


def port_owner_pid(port: int) -> int | None:
    """Return the PID listening on local `port` (Windows `netstat -ano` or POSIX `lsof`), or None."""
    try:
        if IS_WINDOWS:
            out = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3.0,
                creationflags=_WINDOWS_FLAGS,
            ).stdout
            needle = f":{int(port)}"
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(needle):
                    try:
                        pid = int(parts[4])
                        if pid > 0:
                            return pid
                    except ValueError:
                        continue
            return None
        out = subprocess.run(
            ["lsof", "-ti", f"tcp:{int(port)}", "-sTCP:LISTEN"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
        ).stdout
        for line in out.splitlines():
            if line.strip().isdigit():
                return int(line.strip())
    except Exception:  # noqa: BLE001
        pass
    return None


def _is_our_service(settings: Settings, svc: str, *, timeout: float = 0.8) -> tuple[bool, int | None, str]:
    """Check whether `svc`'s port is answered by OUR `tanukura-tensor` process (never a stranger).

    Returns `(is_ours, reported_pid, code_sig)`.
    """
    c = _cfg(settings, svc)
    base = f"http://{c.host}:{c.port}"
    if svc == "serve-bridge":
        h = probes.get_json(base + "/health", timeout=timeout)
        if isinstance(h, dict) and h.get("service") == "tanukura-bridge":
            pid = h.get("pid") if isinstance(h.get("pid"), int) else None
            return True, pid, str(h.get("code_sig") or "")
        m = probes.get_json(base + "/v1/models", timeout=timeout)
        if isinstance(m, dict):
            data = m.get("data") or []
            if any(isinstance(x, dict) and x.get("owned_by") == "tanukura" for x in data):
                return True, None, ""
        return False, None, ""
    if svc == "serve-status":
        st = probes.get_json(base + "/status", timeout=timeout)
        if isinstance(st, dict) and "targets" in st:
            return True, None, ""
    return False, None, ""


def _kill_pid(pid: int, *, grace_s: float = 3.0) -> bool:
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return False
    if not alive(pid):
        return True
    _signal(pid, force=False)
    deadline = time.monotonic() + grace_s
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.25)
    if alive(pid):
        _signal(pid, force=True)
        time.sleep(0.25)
    return not alive(pid)


def _request_http_shutdown(settings: Settings, svc: str, *, timeout: float = 1.0) -> bool:
    """Ask our loopback HTTP service (`serve-bridge` / `serve-status`) to drain and exit cleanly.

    Works cleanly for windowless `pythonw.exe` processes on Windows (where non-`/F` `taskkill`
    is ignored) and even across elevation boundaries.
    """
    c = _cfg(settings, svc)
    try:
        req = urllib.request.Request(f"http://{c.host}:{c.port}/shutdown", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:  # noqa: BLE001
        return False


def stop_one(settings: Settings, svc: str, *, grace_s: float = 5.0, heal_orphans: bool = False) -> str | None:
    """Graceful shutdown via loopback `/shutdown` + OS signal, `grace_s` to bow out, then force kill.

    When `heal_orphans=True`, also finds and kills an orphaned *Tanukura* process still holding `svc`'s
    port if its run file was overwritten/missing — never touches foreign processes.
    """
    pid = (read_run(settings, svc) or {}).get("pid")
    stopped = None
    http_asked = _request_http_shutdown(settings, svc)
    if isinstance(pid, int) and alive(pid):
        if http_asked:
            deadline = time.monotonic() + min(grace_s, 2.5)
            while alive(pid) and time.monotonic() < deadline:
                time.sleep(0.15)
        if alive(pid):
            _signal(pid, force=False)
            wait_s = min(grace_s, 1.0) if IS_WINDOWS else grace_s
            deadline = time.monotonic() + wait_s
            while alive(pid) and time.monotonic() < deadline:
                time.sleep(0.2)
            if alive(pid):
                _signal(pid, force=True)
                time.sleep(0.2)
        stopped = f"stopped (pid {pid})" if not alive(pid) else f"still running (pid {pid})"
    elif http_asked:
        stopped = "stopped via /shutdown"
    clear_run(settings, svc)

    if heal_orphans:
        c = _cfg(settings, svc)
        is_ours, reported_pid, _ = _is_our_service(settings, svc)
        if is_ours:
            if not http_asked and _request_http_shutdown(settings, svc):
                time.sleep(0.3)
            orphan_pid = reported_pid or port_owner_pid(c.port)
            if orphan_pid and orphan_pid != pid and _kill_pid(orphan_pid, grace_s=min(grace_s, 2.0)):
                stopped = f"stopped orphan (pid {orphan_pid})"
    return stopped


def stop(settings: Settings, *, heal_orphans: bool = False) -> dict[str, str]:
    out = {}
    for svc in SERVICES:
        if stopped := stop_one(settings, svc, heal_orphans=heal_orphans):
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
           only: tuple[str, ...] = SERVICES, heal: bool = False) -> dict[str, dict]:
    """Idempotent: `{name: {pid, port, healthy, started_now}}`, plus `error` when it could not.

    When `heal=True`, detects a stale `serve-bridge` running older code (`code_sig` mismatch or missing)
    and automatically kills & replaces our own stale PID so updates take effect with zero manual kills.
    Never kills a foreign/stranger process.
    """
    from tanukura_tensor.bridge_openai import bridge_code_sig

    mode = "persistent" if persistent else "clients"
    expected_sig = bridge_code_sig() if heal else ""
    out: dict[str, dict] = {}
    for svc in only:
        c = _cfg(settings, svc)
        entry: dict = {"pid": None, "port": c.port, "healthy": False, "started_now": False}
        if healthy(settings, svc):
            stale_bridge = False
            if heal and svc == "serve-bridge":
                is_ours, reported_pid, running_sig = _is_our_service(settings, svc)
                if is_ours and running_sig != expected_sig:
                    stale_bridge = True
                    target_pid = reported_pid or _recorded(settings, svc) or port_owner_pid(c.port)
                    if target_pid:
                        _kill_pid(target_pid, grace_s=2.5)
                        clear_run(settings, svc)
                        time.sleep(0.25)
            if not stale_bridge:
                entry |= {"pid": _recorded(settings, svc), "healthy": True}
                out[svc] = entry
                continue
        if probes.port_listening(c.host, c.port):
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


# --------------------------------------------------------------------------- #
# Spark units: the registry is the guard rail, not the config
# --------------------------------------------------------------------------- #
def _registered(unit: str) -> str:
    """The unit, when this supervisor is allowed to touch it; `ValueError` when it is not."""
    if unit not in UNITS:
        raise ValueError(f"{unit!r} is not a registered Spark unit: {', '.join(sorted(UNITS))}")
    return unit


def target_ssh(settings: Settings, target: str) -> str:
    """The ssh address of a `[targets.<name>]` entry; `ValueError` when it has none."""
    cfg = settings.targets.get(target)
    if cfg is None:
        raise ValueError(f"{target!r} is not a target in tensor.toml: {', '.join(sorted(settings.targets))}")
    if not cfg.ssh:
        raise ValueError(f"target {target!r} has no ssh address, so its units cannot be reached")
    return cfg.ssh


def _ssh_unit(ssh: str, unit: str, command: str, timeout: float) -> None:
    """Run one `systemctl --user` verb on the node; `RuntimeError` when ssh or systemd refuses."""
    if probes.ssh(ssh, f"{command} {unit}", timeout=timeout) is None:
        raise RuntimeError(f"`{command} {unit}` failed on {ssh} (ssh refused or systemd exited non-zero)")


def unit_active(ssh: str, unit: str, *, timeout: float = 30.0) -> bool:
    """True when the unit is running on that node (`systemctl --user is-active`)."""
    out = probes.ssh(ssh, f"systemctl --user is-active {_registered(unit)}", timeout=timeout)
    return out is not None and out.strip() == "active"


def unit(settings: Settings, target: str, name: str, *, action: str = "status",
         timeout: float = 120.0) -> dict:
    """Start, stop or check one registered Spark unit.

    Returns `{target, ssh, unit, action, active}`. `active` is read back after a start or
    stop rather than assumed: `systemctl --user start` returns once the job is queued, and
    a unit that died on launch would otherwise look started.
    """
    if action not in UNIT_ACTIONS:
        raise ValueError(f"{action!r} is not a unit action: {', '.join(UNIT_ACTIONS)}")
    ssh = target_ssh(settings, target)
    unit_name = _registered(name)
    if action in ("start", "stop"):
        _ssh_unit(ssh, unit_name, f"systemctl --user {action}", timeout)
    return {"target": target, "ssh": ssh, "unit": unit_name, "action": action,
            "active": unit_active(ssh, unit_name, timeout=timeout)}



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
