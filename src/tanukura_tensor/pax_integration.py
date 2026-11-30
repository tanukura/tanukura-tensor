"""Register tanukura-tensor with Code Puppy through Pax's own stores. Runs under Code Puppy's Python.

Code Puppy is a Pax distribution, so its user MCP servers and saved models live in Pax's
`MCPStore` (mcp.json) and `SettingsStore` (config.db), rooted at Code Puppy's config folder
(`code_puppy.identity.config_dir()`, which honours XDG_CONFIG_HOME). This file uses only
those public classes and never touches the files or tables itself, so whatever Pax
validates (server names, schemas, atomic private writes) it validates here too.

It imports nothing from tanukura-tensor, because it runs in Code Puppy's interpreter, not
ours: the installer calls `<code-puppy python> pax_integration.py <verb>` with a JSON spec
on stdin and reads one JSON object back.

    snapshot  -> what is there now for this server and model (the installer keeps it)
    apply     -> add/replace the stdio MCP server; save the model and its base_url
    revert    -> put back exactly what `snapshot` saw (absent stays absent)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.mcp.settings import Server, StdioServer
from pydantic_ai_pax.mcp.store import MCPStore

_SERVER = TypeAdapter(Server)


def _dir() -> Path:
    from code_puppy import identity  # Code Puppy's own answer to "where is my config?"

    return identity.config_dir()


def _stores() -> tuple[MCPStore, SettingsStore]:
    root = _dir()
    return MCPStore(root), SettingsStore(root / "config.db")


def snapshot(spec: dict) -> dict:
    mcp, store = _stores()
    server = mcp.load().servers.get(spec["server"])
    return {"config_dir": str(_dir()),
            "server": _SERVER.dump_python(server, mode="json", exclude_defaults=True) if server else None,
            "model_saved": spec["model"] in store.models(),
            "model_settings": store.model_settings(spec["model"])}


def apply(spec: dict) -> dict:
    mcp, store = _stores()
    mcp.put(spec["server"], StdioServer(type="stdio", command=spec["command"], args=spec.get("args", []),
                                        env=spec.get("env") or None, description=spec.get("description")))
    store.add_model(name=spec["model"])
    store.save_model_settings(spec["model"], store.model_settings(spec["model"]) | {"base_url": spec["base_url"]})
    return snapshot(spec)


def revert(spec: dict) -> dict:
    prior = spec["prior"]
    mcp, store = _stores()
    if prior.get("server"):
        mcp.put(spec["server"], _SERVER.validate_python(prior["server"]))
    else:
        mcp.delete(spec["server"])
    if prior.get("model_saved"):
        store.add_model(name=spec["model"])
        store.save_model_settings(spec["model"], prior.get("model_settings") or {})
    elif not store.remove_model(name=spec["model"]):
        raise SystemExit(f"{spec['model']} is Code Puppy's default model; pick another in /model, then uninstall again")
    return snapshot(spec)


def main(argv: list[str]) -> int:
    verbs = {"snapshot": snapshot, "apply": apply, "revert": revert}
    if len(argv) != 1 or argv[0] not in verbs:
        print(f"usage: pax_integration.py {{{'|'.join(verbs)}}} < spec.json", file=sys.stderr)
        return 2
    json.dump(verbs[argv[0]](json.load(sys.stdin)), sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
