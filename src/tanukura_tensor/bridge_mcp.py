"""MCP server for Code Puppy, on the official `mcp` SDK (`MCPServer`, stdio).

Tools
- tensor_status     : aggregated snapshot (read-only)
- tensor_catalog    : models on disk (GB10 nodes + LM Studio) and which engines can load each
- tensor_plan_swap  : preflight + the exact swap plan + the approval command (ALWAYS
                      dry-run here; real swaps only via `tanukura-tensor swap ... --execute`)
- tensor_run        : route + (if needed) compile on the GB10 nodes; returns the
                      executor context, and optionally the local model's answer

The SDK owns the protocol (initialize, tools/list, schemas from the signatures, errors as
`isError` results); this module only owns what the tools do. `ToolError` is the SDK's way to
say "bad input" to the model; anything else is reported without its details.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from tanukura_tensor import __version__, catalog, control, monitor, pipeline
from tanukura_tensor.config import Settings
from tanukura_tensor.llm import ChatClient

TOOL_NAMES = ("tensor_status", "tensor_catalog", "tensor_plan_swap", "tensor_run")


class TensorTools:
    """The four tools as plain methods, with every outside dependency injectable."""

    def __init__(self, settings: Settings, *, snap=monitor.snapshot, cluster_factory=None, local_factory=None,
                 cluster_ok=None):
        self.s = settings
        self.snap = snap
        self.cluster_factory = cluster_factory or (
            lambda: ChatClient(pipeline.cluster_api(settings), timeout=settings.compiler.timeout_s))
        self.local_factory = local_factory or (lambda: ChatClient(settings.local.lmstudio_url))
        self.cluster_ok = cluster_ok

    def status(self, ssh: bool = False) -> dict:
        return self.snap(self.s, with_ssh=ssh)

    def catalog(self) -> list[dict]:
        return catalog.rows(self.s, catalog.load(self.s))

    def plan_swap(self, target: str, model: str, force_tp: bool = True) -> dict:
        if target not in self.s.targets:
            raise ToolError(f"unknown target {target!r}; known: {', '.join(self.s.targets)}")
        prep = control.prepare_swap(self.s, target, model, force_tp=force_tp)
        return {"notes": prep["notes"], "preflight": prep["preflight"], "plan": prep["plan"].render(),
                "approve_command": prep["approve_command"], "executed": False}

    async def run(self, task: str, repo: str, execute_local: bool = False) -> dict:
        msgs = [{"role": "user", "content": task}]
        node = self.cluster_factory()
        try:
            prep = await pipeline.prepare(self.s, msgs, Path(repo), node=node, cluster_ok=self.cluster_ok)
        finally:
            await node.aclose()
        out = {"route": asdict(prep.route), "context": prep.context,
               "pack": prep.report.pack.model_dump() if prep.report else None,
               "degraded_chunks": prep.report.degraded if prep.report else 0}
        if execute_local:
            local = self.local_factory()
            try:
                res = await local.chat(self.s.local.executor_model, pipeline.executor_messages(msgs, prep.context),
                                   **pipeline.executor_params(self.s))
                out["answer"] = res.content
            finally:
                await local.aclose()
        return out


def build_server(tools: TensorTools) -> MCPServer:
    """An `MCPServer` exposing `tools`; target names are the configured ones, not a fixed list."""
    srv = MCPServer("tanukura-tensor", version=__version__,
                    instructions="Status, model catalog and dry-run swap plans for GB10 nodes and the local GPU, "
                                 "plus the ContextPack compiler. Nothing here changes what is loaded.")
    known = ", ".join(tools.s.targets) or "none configured"

    @srv.tool(description="Status of the GB10 nodes, LM Studio, local host memory/GPU and leases (read-only).")
    def tensor_status(ssh: bool = False) -> dict:
        return tools.status(ssh)

    @srv.tool(description="Models on disk on each GB10 node and in LM Studio, and which engines can load each (read-only).")
    def tensor_catalog() -> dict:
        return {"rows": tools.catalog()}

    @srv.tool(description=f"Preflight a model swap and return the exact plan and approval command. Never executes. "
                          f"Targets: {known}.")
    def tensor_plan_swap(target: str, model: str, force_tp: bool = True) -> dict:
        return tools.plan_swap(target, model, force_tp)

    @srv.tool(description="Route a coding task; compile a ContextPack on the GB10 nodes when it is big or cross-file.")
    async def tensor_run(task: str, repo: str, execute_local: bool = False) -> dict:
        return await tools.run(task, repo, execute_local)

    return srv


def serve(settings: Settings) -> None:
    """`tanukura-tensor serve-mcp`: stdio, as Code Puppy launches it."""
    build_server(TensorTools(settings)).run("stdio")
