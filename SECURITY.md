# Security Policy

## Reporting a vulnerability

Please report security issues privately through
[GitHub Security Advisories](https://github.com/tanukura/tanukura-tensor/security/advisories/new),
not in public issues. We aim to acknowledge within 3 business days.

## What this tool can do

- It runs `ssh` to the nodes you configure and can stop/start inference containers there,
  but only when you pass `--execute` (and `--confirm-stop` for anything already running).
  Plans, the MCP server and the drawer are read-only.
- Its HTTP endpoints (status, bridge) bind to `127.0.0.1` by default. Do not expose them.
- It stores no credentials. If a key is ever needed, `tensor.toml` names an environment
  variable (`api_key_env`), never the key.

## Repository controls

- `tensor.toml`, `state/` and `eval/results/` are gitignored: they hold your hosts and data.
- `scripts/repo_guard.py` (pre-commit, pre-push, CI) refuses private keys, tokens, private
  LAN / tailnet addresses, home-directory paths and any term listed in your local, gitignored
  `.repo_guard_denylist` (your hostnames, usernames, emails).
- History is never rewritten on `main` and release tags are never moved.
