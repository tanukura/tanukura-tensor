"""Install and uninstall tanukura-tensor's integrations, with a manifest that undoes them.

    python -m tanukura_tensor.installer install   [--code-puppy auto|skip] [--json]
    python -m tanukura_tensor.installer uninstall [--json]
    python -m tanukura_tensor.installer status    [--json]

(`install.py` / `uninstall.py` at the repo root wrap these with the venv itself.)

What install changes, and nothing else:
- `tensor.toml`, copied from `tensor.example.toml` when there is none (yours is never touched).
- Code Puppy, when it is installed: the `tanukura-tensor` stdio MCP server and the
  `openai:tanukura-tensor` model with the bridge's `base_url`, written through Pax's own
  `MCPStore` / `SettingsStore` by `pax_integration.py` under Code Puppy's interpreter.
  Code Puppy itself is never modified.
- Only with `--autostart`: a logon service for the two local services (`autostart.py`) —
  a scheduled task on Windows, a user systemd unit on Linux, a LaunchAgent on macOS.

Nothing is installed on the GB10 nodes: telemetry is a script sent over ssh stdin, and the
engines are started by the launchers already on the nodes.

Each change is recorded with what was there before (`state/install-manifest.json`, a
pydantic model). Uninstall replays the record backwards, restoring the prior values
exactly (absent stays absent), then deletes it. Both are idempotent: a second install
keeps the first record's "before", and a second uninstall finds nothing to do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from tanukura_tensor import __version__, autostart
from tanukura_tensor.config import PROJECT_ROOT, Settings, load_settings

PAX_SCRIPT = Path(__file__).with_name("pax_integration.py")
MCP_SERVER = "tanukura-tensor"
CP_MODEL = "openai:tanukura-tensor"

Pax = Callable[[str, dict], dict]
"""`(verb, spec) -> result`: runs pax_integration.py (tests pass a fake)."""


class FileStep(BaseModel):
    kind: Literal["file"] = "file"
    path: str
    sha256: str
    """Content as installed: uninstall removes the file only while it is unchanged."""


class CodePuppyStep(BaseModel):
    kind: Literal["code-puppy"] = "code-puppy"
    python: str
    spec: dict
    prior: dict
    """`pax_integration.py snapshot` from before the first install."""


Step = Annotated[FileStep | CodePuppyStep | autostart.AutostartStep, Field(discriminator="kind")]


class Manifest(BaseModel):
    version: str = __version__
    installed_at: float = Field(default_factory=time.time)
    steps: list[Step] = Field(default_factory=list)

    def find(self, kind: str) -> Step | None:
        return next((s for s in self.steps if s.kind == kind), None)


def manifest_path(root: Path) -> Path:
    return root / "state" / "install-manifest.json"


def load_manifest(root: Path) -> Manifest | None:
    p = manifest_path(root)
    return Manifest.model_validate_json(p.read_text(encoding="utf-8")) if p.is_file() else None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_puppy_python() -> str | None:
    """Code Puppy's interpreter: $TANUKURA_CODE_PUPPY_PYTHON, else its `uv tool` venv."""
    if env := os.environ.get("TANUKURA_CODE_PUPPY_PYTHON"):
        return env if Path(env).is_file() else None
    uv = shutil.which("uv")
    if not uv:
        return None
    out = subprocess.run([uv, "tool", "dir"], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    venv = Path(out.stdout.strip()) / "code-puppy"
    for py in (venv / "Scripts" / "python.exe", venv / "bin" / "python"):
        if py.is_file():
            return str(py)
    return None


def pax_runner(python: str) -> Pax:
    def run(verb: str, spec: dict) -> dict:
        p = subprocess.run([python, str(PAX_SCRIPT), verb], input=json.dumps(spec), capture_output=True, text=True,
                           env=os.environ | {"PYTHONUTF8": "1"})
        if p.returncode != 0:
            raise RuntimeError(f"pax_integration {verb} failed: {(p.stderr or p.stdout).strip()[-800:]}")
        return json.loads(p.stdout)
    return run


def _console_script() -> str:
    name = "tanukura-tensor.exe" if os.name == "nt" else "tanukura-tensor"
    return str(Path(sys.executable).parent / name)


def code_puppy_spec(settings: Settings) -> dict:
    b = settings.bridge
    return {"server": MCP_SERVER, "command": _console_script(), "args": ["serve-mcp"], "env": {"PYTHONUTF8": "1"},
            "description": "GB10 node and local GPU status, model catalog, dry-run swap plans, ContextPack compiler",
            "model": CP_MODEL, "base_url": f"http://{b.host}:{b.port}/v1"}


def install(root: Path = PROJECT_ROOT, *, code_puppy: Literal["auto", "skip"] = "auto",
            pax: Pax | None = None, cp_python: str | None = None, autostart_at_logon: bool = False,
            runner=None) -> list[str]:
    report: list[str] = []
    man = load_manifest(root) or Manifest()
    cfg, example = root / "tensor.toml", root / "tensor.example.toml"
    if not cfg.exists():
        shutil.copyfile(example, cfg)
        man.steps.append(FileStep(path="tensor.toml", sha256=_sha(cfg)))
        report.append("tensor.toml created from tensor.example.toml: fill in your nodes")
    else:
        report.append("tensor.toml kept as it is")
    settings = load_settings(cfg)
    if code_puppy == "auto":
        python = cp_python or (None if pax else code_puppy_python())
        if pax is None and python is None:
            report.append("Code Puppy not found: skipped (re-run install after installing it)")
        else:
            run = pax or pax_runner(python)
            spec = code_puppy_spec(settings)
            step = man.find("code-puppy")
            if step is None:
                step = CodePuppyStep(python=python or "", spec=spec, prior=run("snapshot", spec))
                man.steps.append(step)
            else:
                step.spec = spec  # same change again; the "before" stays the first one
            run("apply", spec)
            report.append(f"Code Puppy: MCP server {MCP_SERVER!r} and model {CP_MODEL!r} registered via Pax")
    if autostart_at_logon:
        report.append(autostart.install(root, man, runner))
    p = manifest_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(man.model_dump_json(indent=2), encoding="utf-8")
    return report


def uninstall(root: Path = PROJECT_ROOT, *, pax: Pax | None = None, runner=None) -> list[str]:
    man = load_manifest(root)
    if man is None:
        return ["nothing installed (no state/install-manifest.json)"]
    report = []
    for step in reversed(man.steps):
        if isinstance(step, CodePuppyStep):
            run = pax or pax_runner(step.python)
            run("revert", step.spec | {"prior": step.prior})
            report.append("Code Puppy: MCP server and model restored to what they were before install")
        elif isinstance(step, autostart.AutostartStep):
            report.append(autostart.revert(step, runner))
        elif isinstance(step, FileStep):
            f = root / step.path
            if f.is_file() and _sha(f) == step.sha256:
                f.unlink()
                report.append(f"{step.path} removed (it did not exist before install)")
            elif f.is_file():
                report.append(f"{step.path} kept: you edited it after install")
    manifest_path(root).unlink()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tanukura_tensor.installer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["install", "uninstall", "status"])
    ap.add_argument("--code-puppy", choices=["auto", "skip"], default="auto")
    ap.add_argument("--autostart", action="store_true", help="also start the services at logon (no console window)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.action == "install":
        out: object = install(code_puppy=a.code_puppy, autostart_at_logon=a.autostart)
    elif a.action == "uninstall":
        out = uninstall()
    else:
        man = load_manifest(PROJECT_ROOT)
        out = man.model_dump(mode="json") if man else {"installed": False}
    print(json.dumps(out, indent=2) if a.json or a.action == "status" else "\n".join(out))  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
