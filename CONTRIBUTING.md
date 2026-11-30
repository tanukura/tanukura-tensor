# Contributing

1. `git config core.hooksPath .githooks` once per clone.
2. `python -m pip install -e ".[dev]"`, then `python -m pytest` (no hardware needed: everything is faked).
3. Keep it small: pydantic models for data, the upstream SDKs (pydantic-settings, `mcp`, Pax)
   instead of hand-rolled equivalents, and no new runtime dependency without a reason in the PR.
4. Anything that changes a node (start/stop/load) must stay behind `--execute` and be covered
   by a dry-run test.
5. Never commit real hostnames, addresses, usernames or keys; `python scripts/repo_guard.py scan-all`
   must pass. Use `example.lan`-style placeholders.
6. Conventional commits (`feat:`, `fix:`, `docs:`...), one logical change per commit.
