#!/usr/bin/env python3
"""Undo `install.py` (standard library only).

    python uninstall.py             # stop the services, restore Code Puppy, remove what install created
    python uninstall.py --keep-venv # ...but leave .venv in place
    python uninstall.py --purge     # also delete state/ (index, logs, leases, catalog)

Restores from `state/install-manifest.json`: Code Puppy's MCP server and model go back to
exactly what they were before install, `tensor.toml` is removed only if install created it
and you have not edited it since, and `.venv` is removed only if install created it.
Safe to run twice.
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
STATE = ROOT / "state"
BOOT = STATE / "bootstrap.json"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-venv", action="store_true")
    ap.add_argument("--purge", action="store_true")
    a = ap.parse_args(argv)
    py = venv_python()
    if py.exists():
        # The services run from .venv; stop them first or Windows keeps its files locked.
        subprocess.run([str(py), "-m", "tanukura_tensor.cli", "services", "stop"], cwd=ROOT)
        subprocess.run([str(py), "-m", "tanukura_tensor.installer", "uninstall"], cwd=ROOT, check=True)
    boot = json.loads(BOOT.read_text(encoding="utf-8")) if BOOT.exists() else {}
    if boot.get("venv_created") and not a.keep_venv and VENV.exists():
        shutil.rmtree(VENV)
        print(".venv removed (install created it)")
    BOOT.unlink(missing_ok=True)
    if a.purge and STATE.exists():
        shutil.rmtree(STATE)
        print("state/ removed")
    print("uninstalled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
