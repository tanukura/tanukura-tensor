# Code Puppy integration

`python install.py` registers tanukura-tensor with Code Puppy (1.0.x, built on
pydantic-ai-pax) through Pax's own stores. Nothing here writes Code Puppy's files by hand,
and the installed Code Puppy package is never modified.

| What | Pax API used | Where it lands |
|---|---|---|
| MCP server `tanukura-tensor` | `pydantic_ai_pax.mcp.store.MCPStore.put` with a `StdioServer` | `<code puppy config dir>/mcp.json` |
| Model `openai:tanukura-tensor` | `pydantic_ai_pax.config.settings_store.SettingsStore.add_model` / `save_model_settings` | Code Puppy's settings store |

The config dir is whatever `code_puppy.identity.config_dir()` returns (it honours
`XDG_CONFIG_HOME`; the default is `~/.code_puppy`). The installer runs a small helper,
`tanukura_tensor.pax_integration`, under **Code Puppy's own interpreter**, so it always uses
the Pax version Code Puppy shipped with. It finds that interpreter in `uv tool dir`, or in
`$TANUKURA_CODE_PUPPY_PYTHON`.

Before it changes anything, the helper snapshots what was there. The snapshot goes into
`state/install-manifest.json`, so `python uninstall.py` puts back exactly that: an entry that
did not exist is removed, and one that already existed is restored.

## Services (hidden, no console windows)

```bash
tanukura-tensor services start     # status :8765 (+ one ssh agent per GB10 node) and bridge :8766
tanukura-tensor services status
tanukura-tensor services stop      # ends only the recorded PIDs and their children
```

Logs go to `state/logs/`.

## MCP tools

These tools are served with the upstream `mcp` SDK (`mcp.server.MCPServer`):

- `tensor_status`
- `tensor_catalog`
- `tensor_plan_swap`: dry run only; it returns the command you approve.
- `tensor_run`: runs the ContextPack compiler.

The tool descriptions list the targets configured in your `tensor.toml`.

## The `tanukura-tensor` model

- The model is `openai:tanukura-tensor`, with `base_url = http://127.0.0.1:8766/v1` (from
  `[bridge]` in `tensor.toml`).
- The OpenAI provider expects *a* key. If `OPENAI_API_KEY` is not set, add a `/keys` entry
  with any placeholder value (the bridge ignores it). Never use a real key here.
- The repo used for compilation is `[bridge].repo_root`, or the `X-Tanukura-Repo` header.
- Each reply carries `X-Tanukura-Route` (`direct-local: …`, `cluster-pack: …`, `memo`).

## Model control from the prompt (with tanukura-bento-suite)

```
/t tensor                          live table
/t tensor models [--refresh]       what is on disk where, and which engine can load it
/t tensor plan <model> [<target>]  dry run (auto: the local GPU for GGUF, else a GB10 node holding it, TP2 if it doesn't fit)
/t tensor swap <model> <target> --execute --confirm-stop <group>   a real swap (runs in the background, logs in state/ops)
```
