"""An optional logon service for the two local services: `install.py --autostart`.

    Windows  scheduled task `\\Tanukura\\tanukura-tensor-services`, at logon, hidden, "run only
             when the user is logged on", running `pythonw.exe -m tanukura_tensor.cli services
             ensure --persistent`; registered with `schtasks /Create /XML`.
    Linux    user unit `tanukura-tensor.service` (WantedBy=default.target, Restart=on-failure),
             enabled with `systemctl --user enable --now`.
    macOS    `LaunchAgent dev.tanukura.tensor` (RunAtLoad + KeepAlive), bootstrapped into
             the user's GUI session.

The artifact is rendered here, not copied from the repo, so nothing machine-specific is
committed. Its prior state (absent, or the exact bytes that were there) is recorded in
`state/install-manifest.json` as an `AutostartStep`: uninstall deletes it, or puts the
earlier artifact back byte-for-byte. Idempotent — installing twice keeps the first "before".

A `persistent` service never idle-shuts down (see `clients.py`): it runs until `services
stop` or logoff. Nothing here touches a GB10 node or LM Studio.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from tanukura_tensor import services

TASK_NAME = r"\Tanukura\tanukura-tensor-services"
UNIT = "tanukura-tensor.service"
LABEL = "dev.tanukura.tensor"
DESCRIPTIONS = {"scheduled-task": "a scheduled task at logon", "systemd-user": "a user systemd unit",
                "launch-agent": "a LaunchAgent at login"}


class AutostartStep(BaseModel):
    """What install registered, and what was there before (None: nothing)."""

    kind: Literal["autostart"] = "autostart"
    flavor: str
    path: str
    content: str
    prior: str | None = None
    description: str = ""


@dataclass
class Artifact:
    flavor: str
    path: Path
    content: str


def flavor_for(platform: str | None = None) -> str:
    """Which logon mechanism this OS has."""
    platform = sys.platform if platform is None else platform
    if platform == "win32":
        return "scheduled-task"
    return "systemd-user" if platform.startswith("linux") else "launch-agent"


def command(root: Path) -> list[str]:
    """What the artifact runs: the services, ensured hidden, never idle-shut down."""
    return [services.launcher(), "-m", "tanukura_tensor.cli", "services", "ensure", "--persistent"]


def render(root: Path, *, flavor: str | None = None, home: Path | None = None) -> Artifact:
    """The artifact for this OS: where it lives and exactly what goes in it."""
    flavor = flavor or flavor_for()
    home = Path.home() if home is None else home
    argv, workdir = command(root), str(root)
    if flavor == "scheduled-task":
        path = root / "state" / "autostart" / "tanukura-tensor-services.xml"
        content = _windows_xml(argv, workdir)
    elif flavor == "systemd-user":
        path = home / ".config" / "systemd" / "user" / UNIT
        content = _systemd_unit(argv, workdir)
    elif flavor == "launch-agent":
        path = home / "Library" / "LaunchAgents" / f"{LABEL}.plist"
        content = _launch_agent(argv, workdir)
    else:
        raise ValueError(f"unknown autostart flavor: {flavor}")
    return Artifact(flavor, path, content)


def _windows_xml(argv: list[str], workdir: str) -> str:
    args = " ".join(argv[1:])
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>tanukura-tensor: starts the local status and bridge services at logon, hidden</Description>
    <URI>{TASK_NAME}</URI>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger><Enabled>true</Enabled></LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{argv[0]}</Command>
      <Arguments>{args}</Arguments>
      <WorkingDirectory>{workdir}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def _systemd_unit(argv: list[str], workdir: str) -> str:
    return f"""[Unit]
Description=tanukura-tensor status and bridge services (hidden, local only)

[Service]
Type=simple
WorkingDirectory={workdir}
ExecStart={" ".join(argv)}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
"""


def _launch_agent(argv: list[str], workdir: str) -> str:
    args = "\n".join(f"        <string>{a}</string>" for a in argv)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{args}
    </array>
    <key>WorkingDirectory</key>
    <string>{workdir}</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
</dict>
</plist>
"""


def _encoding(flavor: str) -> str:
    """`schtasks` wants Unicode XML; the others are plain text."""
    return "utf-16" if flavor == "scheduled-task" else "utf-8"


def _run(runner, argv: list[str], **kw):
    return runner(argv, capture_output=True, text=True, **kw)


def prior_bytes(flavor: str, path: Path, runner=None) -> str | None:
    """The artifact that is there now, exactly as it is (None: nothing was there)."""
    if flavor == "scheduled-task":
        out = _run(runner or subprocess.run, ["schtasks", "/Query", "/TN", TASK_NAME, "/XML"])
        return out.stdout if out.returncode == 0 else None
    return path.read_text(encoding=_encoding(flavor)) if path.is_file() else None


def _enable(flavor: str, path: Path, runner) -> None:
    if flavor == "scheduled-task":
        _run(runner, ["schtasks", "/Create", "/TN", TASK_NAME, "/XML", str(path), "/F"])
    elif flavor == "systemd-user":
        _run(runner, ["systemctl", "--user", "daemon-reload"])
        _run(runner, ["systemctl", "--user", "enable", "--now", UNIT])
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        _run(runner, ["launchctl", "bootstrap", f"gui/{uid}", str(path)])


def _disable(flavor: str, path: Path, runner) -> None:
    if flavor == "scheduled-task":
        _run(runner, ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"])
    elif flavor == "systemd-user":
        _run(runner, ["systemctl", "--user", "disable", "--now", UNIT])
        _run(runner, ["systemctl", "--user", "daemon-reload"])
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        _run(runner, ["launchctl", "bootout", f"gui/{uid}", str(path)])


def _write(step: AutostartStep, content: str) -> Path:
    path = Path(step.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding=_encoding(step.flavor))
    return path


def apply(step: AutostartStep, runner=None) -> None:
    """Write the artifact and register it with the OS."""
    _enable(step.flavor, _write(step, step.content), runner or subprocess.run)


def revert(step: AutostartStep, runner=None) -> str:
    """Delete what install registered, or put the earlier artifact back byte-for-byte."""
    runner = runner or subprocess.run
    path = Path(step.path)
    if step.prior is None:
        _disable(step.flavor, path, runner)
        path.unlink(missing_ok=True)
        return "autostart: logon service removed"
    _enable(step.flavor, _write(step, step.prior), runner)
    return "autostart: logon service restored to what was there before"


def install(root: Path, man, runner=None) -> str:
    """Add (or refresh) the `AutostartStep` on `man` and register it. Returns the report line."""
    art = render(root)
    step = man.find("autostart")
    if step is None:
        step = AutostartStep(flavor=art.flavor, path=str(art.path), content=art.content,
                             prior=prior_bytes(art.flavor, art.path, runner),
                             description=DESCRIPTIONS[art.flavor])
        man.steps.append(step)
    else:  # same change again; the "before" stays the first one
        step.flavor, step.path, step.content, step.description = art.flavor, str(art.path), art.content, DESCRIPTIONS[art.flavor]
    apply(step, runner)
    return f"autostart: {DESCRIPTIONS[step.flavor]} starts the services at logon (no console window)"
