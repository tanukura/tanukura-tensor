"""install -> uninstall puts everything back; both are idempotent."""

import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from tanukura_tensor import installer

EXAMPLE = Path(__file__).resolve().parents[1] / "tensor.example.toml"


class FakePax:
    """Code Puppy's two stores as one dict, behind the same verbs as pax_integration.py."""

    def __init__(self, server=None, model_saved=False, model_settings=None):
        self.state = {"server": server, "model_saved": model_saved, "model_settings": model_settings or {}}
        self.calls: list[str] = []

    def __call__(self, verb, spec):
        self.calls.append(verb)
        if verb == "apply":
            self.state = {"server": {"type": "stdio", "command": spec["command"], "args": spec["args"]},
                          "model_saved": True, "model_settings": self.state["model_settings"] | {"base_url": spec["base_url"]}}
        elif verb == "revert":
            self.state = {k: spec["prior"][k] for k in ("server", "model_saved", "model_settings")}
        return json.loads(json.dumps(self.state))


@pytest.fixture
def root(tmp_path):
    shutil.copyfile(EXAMPLE, tmp_path / "tensor.example.toml")
    return tmp_path


def test_round_trip_restores_a_machine_that_had_nothing(root):
    pax = FakePax()
    before = dict(pax.state)
    installer.install(root, pax=pax)
    assert (root / "tensor.toml").is_file() and pax.state["model_saved"] and pax.state["server"]
    installer.install(root, pax=pax)  # twice is the same as once
    assert [s.kind for s in installer.load_manifest(root).steps] == ["file", "code-puppy"]
    installer.uninstall(root, pax=pax)
    assert pax.state == before and not (root / "tensor.toml").exists()
    assert not installer.manifest_path(root).exists()
    assert installer.uninstall(root, pax=pax) == ["nothing installed (no state/install-manifest.json)"]


def test_round_trip_restores_what_was_there_before(root):
    (root / "tensor.toml").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    old = {"type": "stdio", "command": "old-tensor", "args": ["x"]}
    pax = FakePax(server=old, model_saved=True, model_settings={"base_url": "http://old/v1", "temperature": 0.2})
    before = json.loads(json.dumps(pax.state))
    installer.install(root, pax=pax)
    assert pax.state["model_settings"] == {"base_url": "http://127.0.0.1:8766/v1", "temperature": 0.2}
    installer.uninstall(root, pax=pax)
    assert pax.state == before and (root / "tensor.toml").is_file()  # yours, so it stays


def test_an_edited_config_survives_uninstall(root):
    installer.install(root, pax=FakePax())
    (root / "tensor.toml").write_text("# mine\n", encoding="utf-8")
    assert any("kept" in line for line in installer.uninstall(root, pax=FakePax()))
    assert (root / "tensor.toml").read_text(encoding="utf-8") == "# mine\n"


def _code_puppy_python():
    py = installer.code_puppy_python()
    return py if py and subprocess.run([py, "-c", "import pydantic_ai_pax, code_puppy"]).returncode == 0 else None


@pytest.mark.skipif(_code_puppy_python() is None, reason="Code Puppy is not installed here")
def test_the_real_pax_stores_round_trip_in_a_scratch_config(root, tmp_path, monkeypatch):
    """Through Code Puppy's own interpreter and Pax's MCPStore/SettingsStore, in a throwaway XDG dir."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    py = _code_puppy_python()
    pax = installer.pax_runner(py)
    spec = installer.code_puppy_spec(installer.load_settings(EXAMPLE))
    before = pax("snapshot", spec)
    cfg_dir = Path(before["config_dir"])
    assert str(tmp_path) in str(cfg_dir)  # never the real ~/.code_puppy
    installer.install(root, pax=pax, cp_python=py)
    after = pax("snapshot", spec)
    assert after["server"]["command"].endswith(("tanukura-tensor", "tanukura-tensor.exe")) and after["model_saved"]
    with sqlite3.connect(cfg_dir / "config.db") as db:
        assert db.execute("select settings_json from model_settings where model = ?", (installer.CP_MODEL,)).fetchone()
    installer.uninstall(root, pax=pax)
    assert pax("snapshot", spec) == before
