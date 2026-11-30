# Changelog

## 0.1.0 (unreleased)

- Model placement on GB10 nodes, TP groups and the local GPU, with preflight and dry-run plans.
- Hardware discovery: hostnames, board models and GPU architectures name every target.
- ContextPack compiler, router, index cache and eval harness.
- Monitor (persistent ssh agents, engine metrics) feeding the Bento drawer.
- Code Puppy: MCP server on the official `mcp` SDK; OpenAI-compatible bridge; registration
  through Pax's `MCPStore` / `SettingsStore`.
- `install.py` / `uninstall.py` with a manifest that restores the previous state; Python service control.
