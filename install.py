#!/usr/bin/env python3
"""Install tanukura-tensor on this machine (standard library only; Python 3.11+).

    python install.py                    # venv + package + config + Code Puppy registration
    python install.py --code-puppy skip  # leave Code Puppy alone
    python install.py --autostart        # also start the services at logon (no console window)
    python install.py --dry-run          # print the steps, change nothing

1. `.venv` beside this file (`python -m venv`), unless one is there already.
2. This package into it (`uv pip install -e .` when uv is on PATH, else pip; the pinned
   dependency ranges come from pyproject.toml).
3. `python -m tanukura_tensor.installer install` in that venv: tensor.toml from the example
   if you have none, and Code Puppy's MCP server + model through Pax's own stores.
   With `--autostart`, a logon service too: a scheduled task (Windows), a user systemd unit
   (Linux) or a LaunchAgent (macOS) that runs `services ensure --persistent` hidden.
Every change is recorded so `python uninstall.py` can put things back as they were.
Nothing is installed on the GB10 nodes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
BOOT = ROOT / "state" / "bootstrap.json"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def run(argv: list[str], dry: bool) -> None:
    print("+", " ".join(map(str, argv)))
    if not dry:
        subprocess.run([str(a) for a in argv], check=True, cwd=ROOT)


def services(args: list[str], dry: bool) -> bool:
    """`tanukura-tensor services <args>` in the venv; for `status`, True if any service was running."""
    if dry or not venv_python().exists():
        return False
    out = subprocess.run([str(venv_python()), "-m", "tanukura_tensor.cli", "services", *args],
                         cwd=ROOT, capture_output=True, text=True)
    if args == ["status"]:
        try:
            return any(json.loads(out.stdout or "{}").values())
        except ValueError:
            return False
    return out.returncode == 0


def install_package(dry: bool) -> None:
    """uv when it is there (a uv-made venv has no pip), else pip, bootstrapped by ensurepip if missing."""
    if uv := shutil.which("uv"):
        run([uv, "pip", "install", "--quiet", "--python", venv_python(), "-e", ROOT], dry)
        return
    if not dry and subprocess.run([str(venv_python()), "-m", "pip", "--version"], capture_output=True).returncode:
        run([venv_python(), "-m", "ensurepip", "--upgrade"], dry)
    run([venv_python(), "-m", "pip", "install", "--quiet", "-e", ROOT], dry)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code-puppy", choices=["auto", "skip"], default="auto")
    ap.add_argument("--autostart", action="store_true", help="start the services at logon too (no console window)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if sys.version_info < (3, 11):
        raise SystemExit("tanukura-tensor needs Python 3.11+")
    created = not venv_python().exists()
    if created:
        run([sys.executable, "-m", "venv", VENV], a.dry_run)
    if not a.dry_run and not BOOT.exists():  # remember only what WE created, for uninstall
        BOOT.parent.mkdir(parents=True, exist_ok=True)
        BOOT.write_text(json.dumps({"venv_created": created}), encoding="utf-8")
    running = services(["status"], a.dry_run)
    if running:  # their console script is locked on Windows while they run
        services(["stop"], a.dry_run)
    install_package(a.dry_run)
    installer_args = ["install", "--code-puppy", a.code_puppy] + (["--autostart"] if a.autostart else [])
    run([venv_python(), "-m", "tanukura_tensor.installer", *installer_args], a.dry_run)
    if running or a.autostart:
        # A logon service is `persistent`: it never idle-shuts down, so start it that way now.
        services(["start", "--persistent"] if a.autostart else ["start"], a.dry_run)
        print("done. services restarted.")
    else:
        print("done. start the services with: .venv/Scripts/tanukura-tensor services start  (bin/ on Linux/macOS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
