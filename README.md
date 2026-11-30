<div align="center">

# Tanukura Tensor

**Put models on GB10 nodes and the local GPU, compile bounded ContextPacks on the cluster, and watch it all from the Bento drawer**

<p>
  <a href="https://github.com/tanukura"><img src="https://img.shields.io/badge/Tanukura-Tensor_v0.1.0-BA2F1D?style=flat" alt="Tanukura Tensor v0.1.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0EA5E9?style=flat" alt="License MIT" /></a>
  <a href="https://github.com/tanukura/tanukura-tensor/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/tanukura/tanukura-tensor/ci.yml?branch=main&style=flat&label=CI" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Hardware-GB10_%C2%B7_Blackwell-76B900?style=flat&logo=nvidia&logoColor=white" alt="GB10 · Blackwell" />
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Built_on-pydantic_%C2%B7_pydantic--settings_%C2%B7_MCP-E92063?style=flat&logo=pydantic&logoColor=white" alt="pydantic · pydantic-settings · MCP" />
  <img src="https://img.shields.io/badge/Code_Puppy-Pax_MCP_%2B_model-7C3AED?style=flat" alt="Code Puppy integration" />
  <img src="https://img.shields.io/badge/Platform-Windows_%C2%B7_macOS_%C2%B7_Linux-F59E0B?style=flat" alt="Cross-Platform" />
  <img src="https://img.shields.io/badge/Visibility-Open_Source-52525B?style=flat" alt="Open Source" />
</p>

<p>
  <em>
    The model-placement and context-compiler companion to
    <a href="https://github.com/tanukura/tanukura-tui"><strong>Tanukura TUI</strong></a> and
    <a href="https://github.com/tanukura"><strong>Tanukura Bento</strong></a>.
  </em>
</p>

</div>

---

## Overview

`tanukura-tensor` runs on your workstation and drives a small inference cluster:

- **Discovery, not configuration.** Each node is named by its own hostname and grouped by its
  board (`GB10` for DGX Spark-class nodes); the local GPU is named by its model and
  architecture (for example `RTX 5060 Ti · Blackwell sm_120`). `tensor.toml` only says how to
  reach things.
- **Model placement.** Load or swap a model on one node, on a tensor-parallel group, or on the
  local GPU (LM Studio). Every swap is a dry-run plan first, with a preflight (memory, weights,
  licence, engine) and an explicit `--execute --confirm-stop` to run it.
- **ContextPack compiler.** Big or cross-file tasks are summarised on the cluster into a bounded
  pack, then answered by the local model.
- **Monitoring.** One persistent ssh session per node streams temperature, memory and
  containers; engine metrics give decode/prefill tok/s. A tiny HTTP endpoint feeds the
  Bento drawer (`alt+y`) and the Command Center.
- **Code Puppy.** An MCP server (`tensor_status`, `tensor_catalog`, `tensor_plan_swap`,
  `tensor_run`) and an OpenAI-compatible bridge model, registered through Pax's own stores.

## Install

Standalone, from a clone (Python 3.11+, standard library only until the venv exists):

```bash
git clone https://github.com/tanukura/tanukura-tensor.git
cd tanukura-tensor
python install.py                 # .venv, the package, tensor.toml, Code Puppy registration
.venv/Scripts/tanukura-tensor services start     # Linux/macOS: .venv/bin/tanukura-tensor
```

Or from Tanukura TUI, which fetches the latest release tag (or the default branch) and runs
the same installer:

```bash
python -m tanukura_tui.tensor_addon install
```

Then edit `tensor.toml` (gitignored) with how to reach your nodes; see
[`tensor.example.toml`](tensor.example.toml).

### What gets installed where

| Where | What |
| :--- | :--- |
| This folder | `.venv` (if absent), the package, `tensor.toml` (if absent), `state/` at run time |
| Code Puppy config (via Pax `MCPStore` / `SettingsStore`) | MCP server `tanukura-tensor`, model `openai:tanukura-tensor` with the bridge `base_url` |
| GB10 nodes | **Nothing.** Telemetry is a script sent over ssh stdin; engines use the launchers already on the nodes |

### Uninstall

```bash
python uninstall.py               # stop services, restore Code Puppy, remove what install created
python uninstall.py --purge       # also delete state/ (index, logs, leases)
python -m tanukura_tui.tensor_addon uninstall   # if Tanukura TUI installed it: also removes the clone
```

Every change is recorded in `state/install-manifest.json` with what was there before; uninstall
replays it backwards. Both directions are idempotent, and `tests/test_install.py` round-trips
them, including once through Code Puppy's real Pax stores in a scratch config folder.

## Usage

```bash
tanukura-tensor status                       # every target: dot, model, tok/s, temperature
tanukura-tensor catalog --refresh            # what is on disk where, and which engine can load it
tanukura-tensor swap <target> <model>        # dry-run plan + preflight
tanukura-tensor swap <target> <model> --execute --confirm-stop <running-target>
tanukura-tensor services start|stop|restart|status
```

In Code Puppy: `/t tensor`, `/t tensor models`, `/t tensor plan <model>`.

## Configuration

`tensor.toml` is loaded with **pydantic-settings**: constructor arguments, then environment
variables `TANUKURA_TENSOR_<SECTION>__<FIELD>` (for example `TANUKURA_TENSOR_STATUS__PORT=9000`),
then the file. Target keys are ids only; display names come from discovery unless you set
`label`.

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [`src/tanukura_tensor/`](src/tanukura_tensor/) | The package: config, discovery, monitor, targets/backends, compiler, bridges, installer |
| [`tests/`](tests/) | Unit tests, all with fakes; no hardware or network needed |
| [`install.py`](install.py) / [`uninstall.py`](uninstall.py) | Standard-library bootstrap and its exact undo |
| [`tensor.example.toml`](tensor.example.toml) | Example config with placeholder hosts |
| [`scripts/repo_guard.py`](scripts/repo_guard.py) | Secret / PII / LAN-address scanner used by the hooks and CI |
| [`.githooks/`](.githooks/) | `pre-commit` and `pre-push` running the guard (`git config core.hooksPath .githooks`) |
| [`DESIGN.md`](DESIGN.md) · [`INTEGRATION.md`](INTEGRATION.md) · [`CODE_PUPPY.md`](CODE_PUPPY.md) | Design notes and integration guides |

## Development

```bash
git config core.hooksPath .githooks
python -m pip install -e ".[dev]"
python -m pytest
python scripts/repo_guard.py scan-all
```

## Security

See [SECURITY.md](SECURITY.md). Never commit `tensor.toml`, hostnames, addresses or keys;
the guard and CI refuse them.

## License

[MIT](LICENSE)
