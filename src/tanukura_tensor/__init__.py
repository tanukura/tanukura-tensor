"""tanukura-tensor: GB10 map-reduce context compiler feeding a local GPU executor.

Modules
- config    : load tensor.toml into typed settings
- probes    : tiny read-only network/ssh helpers shared by everything else
- localhost : local host memory guard (commit charge, RAM, VRAM, vmmem, ComfyUI)
- targets   : target registry, leases (locks), preflight, load/unload plans
- compiler  : ContextPack schema, chunking, fan-out, reduce, source-slice injection
- index_cache: SQLite summaries keyed by git blob hash
- router    : token + cross-file routing
- discovery : node names from hostname, board (DMI / device tree) and GPU model + compute capability
- monitor   : one aggregated status snapshot (+ tiny HTTP endpoint)
- bridge_openai / bridge_mcp : Code Puppy bridges (OpenAI model, MCP tools)
- installer : pydantic install manifest; registers with Code Puppy through Pax (pax_integration), reversible
- services  : start/stop the hidden status + bridge services
- evalh     : eval harness skeleton
"""

__version__ = "0.1.0"
