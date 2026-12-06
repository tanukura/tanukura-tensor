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


def test_bridge_applies_local_request_params_to_the_executor(settings):
    """A thinking executor must not spend the whole budget reasoning; [local].request_params says so."""
    settings.local.request_params = {"reasoning_effort": "none"}
    seen = {}

    def local(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=chat_reply("ok"))

    srv, base = start(settings, local, cluster_ok=False)
    try:
        r = httpx.post(f"{base}/v1/chat/completions",
                       json={"messages": [{"role": "user", "content": "hi"}]}, timeout=10)
        assert r.status_code == 200
        assert seen["reasoning_effort"] == "none" and seen["model"] == "qwen3.5-9b"
    finally:
        srv.shutdown()
        srv.server_close()


def test_bridge_coalesces_mid_thread_system_messages_to_index_zero(settings):
    """Qwen/Bonsai Jinja templates reject any `system` message after index 0; coalesce them cleanly."""
    seen = {}

    def local(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=chat_reply("ok"))

    srv, base = start(settings, local, cluster_ok=False)
    try:
        msgs = [
            {"role": "system", "content": "base rules"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "mid-thread reminder"},
            {"role": "assistant", "content": "hello"},
            {"role": "developer", "content": "tool hint"},
            {"role": "user", "content": "continue"},
        ]
        r = httpx.post(f"{base}/v1/chat/completions", json={"messages": msgs}, timeout=10)
        assert r.status_code == 200
        out_msgs = seen["messages"]
        assert out_msgs[0]["role"] == "system"
        assert "base rules" in out_msgs[0]["content"]
        assert "mid-thread reminder" in out_msgs[0]["content"]
        assert "tool hint" in out_msgs[0]["content"]
        assert all(m["role"] not in ("system", "developer") for m in out_msgs[1:])
    finally:
        srv.shutdown()
        srv.server_close()


def test_bridge_active_repo_endpoint_and_system_prompt_inference(settings, repo):
    """POST /repo and system-prompt workspace detection both route cross-file tasks to cluster-pack."""
    seen = []

    def local(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=chat_reply("ok"))

    srv, base = start(settings, local, cluster_ok=True)
    try:
        # 1. System-prompt workspace inference works even with no header and no /repo call.
        body = {
            "messages": [
                {"role": "system", "content": f"Working directory: {repo}"},
                {"role": "user", "content": "explain how this repo works across modules"},
            ]
        }
        r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=10)
        assert r.status_code == 200
        assert r.headers["X-Tanukura-Route"].startswith("cluster-pack")

        # 2. POST /repo persists the active repo and GET /repo reports it.
        r_set = httpx.post(f"{base}/repo", json={"repo": str(repo)}, timeout=10)
        assert r_set.status_code == 200 and r_set.json()["repo"] == str(repo)
        assert httpx.get(f"{base}/repo", timeout=10).json()["repo"] == str(repo)
    finally:
        srv.shutdown()
        srv.server_close()


def test_bridge_streaming_sse_relay_with_cluster_pack(settings, repo):
    """Streaming requests compile on the cluster, record integer chunk counts, and relay SSE."""
    sse_payload = (
        b'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def local(req):
        return httpx.Response(200, content=sse_payload, headers={"content-type": "text/event-stream"})

    srv, base = start(settings, local, cluster_ok=True)
    try:
        httpx.post(f"{base}/repo", json={"repo": str(repo)}, timeout=10)
        chunks: list[str] = []
        with httpx.stream(
            "POST",
            f"{base}/v1/chat/completions",
            json={
                "model": "tanukura-tensor",
                "stream": True,
                "messages": [{"role": "user", "content": "explain how this repo works across modules"}],
            },
            timeout=10,
        ) as r:
            assert r.status_code == 200
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:])["choices"][0]["delta"]["content"])
        assert "".join(chunks) == "hi"
        act = json.loads((settings.base_dir / "state" / "activity.json").read_text(encoding="utf-8"))
        assert act["compile"]["chunks"] >= 1
        assert act["route"]["decision"] == "cluster-pack"
    finally:
        srv.shutdown()
        srv.server_close()


def test_bridge_back_and_forth_analytics_fingerprint_and_perf(settings, repo):
    """Sparks analyze greenfield/design prompts, re-run when files change, and record per-tier tok/s."""
    seen = []

    def local(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=chat_reply("built it"))

    srv, base = start(settings, local, cluster_ok=True)
    try:
        # 1. Greenfield design/build prompt with NO repo still engages Sparks (`sparks-analyze`)!
        r1 = httpx.post(
            f"{base}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "design and build a project harness for AI agents"}]},
            timeout=10,
        )
        assert r1.status_code == 200
        assert r1.headers["X-Tanukura-Route"].startswith("sparks-analyze")
        assert "<sparks_analysis" in seen[0]["messages"][0]["content"]

        # 2. Standard prefill (pp), decode (tg), e2e, and tpot recorded per tier + overall in GET /perf.
        perf = httpx.get(f"{base}/perf", timeout=10).json()
        assert perf["sparks"]["turns"] >= 1 and perf["sparks"]["prefill_tps"] > 0 and perf["sparks"]["e2e_tps"] > 0
        assert perf["local"]["turns"] >= 1 and perf["local"]["decode_tps"] > 0 and perf["local"]["tpot_ms"] > 0
        assert perf["overall"]["e2e_tps"] > 0 and perf["overall"]["prefill_tps"] > 0 and perf["overall"]["decode_tps"] > 0

        # 3. Repo fingerprint invalidates memo whenever the 5060 Ti writes a new file on disk.
        body = {"messages": [{"role": "user", "content": "refactor f across a.py and b.py"}]}
        r2 = httpx.post(f"{base}/v1/chat/completions", json=body, headers={"X-Tanukura-Repo": str(repo)}, timeout=10)
        assert r2.headers["X-Tanukura-Route"].startswith("cluster-pack")
        (repo / "new_feature.py").write_text("def hello():\n    return 42\n", encoding="utf-8")
        r3 = httpx.post(f"{base}/v1/chat/completions", json=body, headers={"X-Tanukura-Repo": str(repo)}, timeout=10)
        assert r3.headers["X-Tanukura-Route"].startswith("cluster-pack")

        # 4. POST /perf/reset clears counters cleanly.
        assert httpx.post(f"{base}/perf/reset", timeout=10).status_code == 200
        assert httpx.get(f"{base}/perf", timeout=10).json() == {}

        # 5. System-only / tool-only AND list-content user messages satisfy Qwen3/Bonsai Jinja `is string`.
        r4 = httpx.post(
            f"{base}/v1/chat/completions",
            json={"messages": [{"role": "system", "content": "You are helpful."}, {"role": "assistant", "content": "working"}]},
            timeout=10,
        )
        assert r4.status_code == 200
        last_msgs = seen[-1]["messages"]
        assert last_msgs[0]["role"] == "system"
        assert any(m["role"] == "user" and isinstance(m["content"], str) and m["content"].strip() for m in last_msgs[1:])

        r5 = httpx.post(
            f"{base}/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": "STATIC_PREFIX"},
                    {"role": "user", "content": [{"type": "text", "text": "design and build a project"}]},
                ]
            },
            timeout=10,
        )
        assert r5.status_code == 200
        out5 = seen[-1]["messages"]
        # Static system prompt stays at byte 0 (preserving LM Studio KV prefix cache), Sparks analysis appended after.
        assert out5[0]["content"].startswith("STATIC_PREFIX")
        assert "<sparks_analysis" in out5[0]["content"]
        # List-content user prompt flattened to plain `str` so `message.content is string` holds.
        assert isinstance(out5[1]["content"], str) and "design and build" in out5[1]["content"]
    finally:
        srv.shutdown()
        srv.server_close()
