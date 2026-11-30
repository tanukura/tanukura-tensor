"""OpenAI bridge (route -> compile -> forward, stream relay) and MCP stdio server, all with fakes."""

import asyncio
import io
import json
import threading

import httpx
from conftest import chat_reply, free_port, pack_json
from mcp.client import Client

from tanukura_tensor.bridge_mcp import TOOL_NAMES, TensorTools, build_server
from tanukura_tensor.bridge_openai import make_bridge
from tanukura_tensor.llm import ChatClient


def fake_node():
    async def h(req):
        return httpx.Response(200, json=chat_reply(pack_json("src/pkg/a.py", 4, 5)))
    return ChatClient("http://node.test/v1", transport=httpx.MockTransport(h))


def start(settings, local_handler, cluster_ok=True):
    settings.bridge.port = free_port()
    srv = make_bridge(settings, cluster_factory=fake_node, local_transport=httpx.MockTransport(local_handler), cluster_ok=cluster_ok)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{settings.bridge.port}"


def test_bridge_models_and_pack_injection(settings, repo):
    seen = []

    def local(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=chat_reply("done"))

    srv, url = start(settings, local)
    try:
        assert httpx.get(f"{url}/v1/models").json()["data"][0]["id"] == "tanukura-tensor"
        body = {"model": "tanukura-tensor", "messages": [{"role": "user", "content": "refactor f across a.py and b.py"}],
                "tools": [{"type": "function", "function": {"name": "edit"}}]}
        r = httpx.post(f"{url}/v1/chat/completions", json=body, headers={"X-Tanukura-Repo": str(repo)}, timeout=10)
        assert r.status_code == 200 and r.json()["model"] == "tanukura-tensor"
        assert r.headers["X-Tanukura-Route"].startswith("cluster-pack")
        fwd = seen[0]
        assert fwd["model"] == "qwen3.5-9b" and fwd["tools"] == body["tools"]
        assert fwd["messages"][0]["role"] == "system" and "<source path=\"src/pkg/a.py\" lines=\"2-5\">" in fwd["messages"][0]["content"]
        # follow-up turn of the same conversation reuses the compiled context
        body["messages"] += [{"role": "assistant", "content": "ok"}, {"role": "tool", "content": "res"}]
        r2 = httpx.post(f"{url}/v1/chat/completions", json=body, headers={"X-Tanukura-Repo": str(repo)}, timeout=10)
        assert r2.headers["X-Tanukura-Route"] == "memo" and "<context_pack>" in seen[1]["messages"][0]["content"]
    finally:
        srv.shutdown(); srv.server_close()


def test_bridge_small_task_is_passthrough_and_streams(settings, repo):
    seen = []
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

    def local(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    srv, url = start(settings, local)
    try:
        body = {"model": "tanukura-tensor", "stream": True, "messages": [{"role": "user", "content": "fix typo"}]}
        with httpx.stream("POST", f"{url}/v1/chat/completions", json=body, headers={"X-Tanukura-Repo": str(repo)}, timeout=10) as r:
            data = b"".join(r.iter_bytes())
            assert r.headers["X-Tanukura-Route"].startswith("direct-local")
        assert data == sse and seen[0]["messages"] == body["messages"]
    finally:
        srv.shutdown(); srv.server_close()


def test_bridge_reports_local_down(settings):
    def local(req):
        raise httpx.ConnectError("refused")
    srv, url = start(settings, local, cluster_ok=False)
    try:
        r = httpx.post(f"{url}/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}, timeout=10)
        assert r.status_code == 503 and "LM Studio" in r.json()["error"]["message"]
    finally:
        srv.shutdown(); srv.server_close()


def mcp(settings):
    async def lh(req):
        return httpx.Response(200, json=chat_reply("local answer"))
    return build_server(TensorTools(settings, snap=lambda s, with_ssh=False: {"ok": True, "ssh": with_ssh},
                                    cluster_factory=fake_node, cluster_ok=True,
                                    local_factory=lambda: ChatClient("http://l/v1", transport=httpx.MockTransport(lh))))


def _text(result) -> object:
    assert not result.is_error, result
    return json.loads(result.content[0].text)


def test_mcp_protocol_and_tools(settings, repo):
    async def go():
        async with Client(mcp(settings)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            status = _text(await c.call_tool("tensor_status", {}))
            plan = _text(await c.call_tool("tensor_plan_swap", {"target": "node-tp2", "model": "ds"}))
            run = _text(await c.call_tool("tensor_run", {"task": "rename g across every module", "repo": str(repo),
                                                         "execute_local": True}))
            return names, status, plan, run
    names, status, plan, run = asyncio.run(go())
    assert names == set(TOOL_NAMES)
    assert status == {"ok": True, "ssh": False}
    assert plan["executed"] is False and "--nnodes 2" in plan["plan"] and plan["approve_command"].endswith("--execute")
    assert run["route"]["route"] == "cluster-pack" and run["answer"] == "local answer" and "<context_pack>" in run["context"]


def test_mcp_bad_args_are_tool_errors(settings):
    async def go():
        async with Client(mcp(settings)) as c:
            return await c.call_tool("tensor_plan_swap", {"target": "nope", "model": "ds"})
    r = asyncio.run(go())
    assert r.is_error and "unknown target" in r.content[0].text
