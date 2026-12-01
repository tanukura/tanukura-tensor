"""OpenAI-compatible bridge on 127.0.0.1 exposing one model: `tanukura-tensor`.

Code Puppy talks to it like any custom OpenAI endpoint. Per request:
  1. route (router.decide) on the conversation + repo
  2. if cluster-pack: compile a ContextPack on the GB10 nodes (cached per conversation)
  3. forward to LM Studio's executor model with the context prepended as a
     system message; tools / stream / temperature pass straight through, so
     Code Puppy's tool calling keeps working. SSE is relayed chunk by chunk.
Repo comes from the `X-Tanukura-Repo` header, the body field `tanukura_repo`,
or [bridge].repo_root. No repo -> pure passthrough to the local model.

Shutdown: `drain()` refuses new requests and waits up to `[services] drain_s` for the ones
in flight, so an idle shutdown never cuts a reply in half.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from tanukura_tensor import activity, pipeline
from tanukura_tensor.config import Settings
from tanukura_tensor.llm import ChatClient


def make_bridge(settings: Settings, *, cluster_factory=None, local_transport: httpx.BaseTransport | None = None,
                cluster_ok: bool | None = None, drain_s: float | None = None) -> ThreadingHTTPServer:
    memo = pipeline.ContextMemo()
    model_id = settings.bridge.model_id
    local = httpx.Client(base_url=settings.local.lmstudio_url.rstrip("/"), timeout=600, transport=local_transport)
    cluster_factory = cluster_factory or (lambda: ChatClient(pipeline.cluster_api(settings), timeout=settings.compiler.timeout_s))
    drain_s = settings.services.drain_s if drain_s is None else drain_s
    inflight = {"n": 0}
    lock = threading.Lock()
    closing = threading.Event()

    async def _prepare(messages, repo):
        node = cluster_factory()
        try:
            return await pipeline.prepare(settings, messages, repo, node=node, cluster_ok=cluster_ok)
        finally:
            await node.aclose()

    def _enter() -> None:
        with lock:
            inflight["n"] += 1

    def _leave() -> None:
        with lock:
            inflight["n"] -= 1

    def drain(timeout: float | None = None) -> bool:
        """Refuse new requests, then let the ones in flight finish (up to `timeout`)."""
        closing.set()
        deadline = time.monotonic() + (drain_s if timeout is None else timeout)
        while time.monotonic() < deadline:
            with lock:
                if not inflight["n"]:
                    return True
            time.sleep(0.05)
        with lock:
            return not inflight["n"]

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _json(self, code: int, obj: dict, headers: dict | None = None) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "tanukura"}]})
            elif self.path.rstrip("/") == "/health":
                self._json(200, {"status": "ok"})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):  # noqa: N802
            if closing.is_set():  # draining: refuse new work rather than half-serve it
                self._json(503, {"error": {"message": "bridge is shutting down"}}, {"Connection": "close"})
                return
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._json(404, {"error": {"message": "not found"}})
                return
            _enter()
            try:
                self._chat()
            finally:
                _leave()

        def _chat(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                self._json(400, {"error": {"message": "invalid JSON"}})
                return
            messages = body.get("messages") or []
            repo_s = self.headers.get("X-Tanukura-Repo") or body.pop("tanukura_repo", None) or settings.bridge.repo_root
            repo = Path(repo_s) if repo_s else None
            key = memo.key(messages, repo)
            context, route = memo.get(key), "memo"
            if context is None:
                try:
                    prep = asyncio.run(_prepare(messages, repo))
                except Exception as exc:  # compile failure: degrade to local, say so
                    prep, route = None, f"direct-local (compile error: {type(exc).__name__})"
                if prep:
                    route = f"{prep.route.route}: {prep.route.reason}"
                    context = prep.context
                    if context:
                        memo.put(key, context)
                    if prep.report:  # the drawer's "compile" line
                        rep = prep.report
                        activity.record(settings, "compile", repo=repo.name if repo else "", errors=len(rep.errors),
                                        degraded=rep.degraded, status="degraded" if rep.degraded or rep.errors else "ok")
                elif route.startswith("direct-local (compile error"):
                    activity.record(settings, "compile", repo=repo.name if repo else "", status="error", detail=route)
            activity.record(settings, "route", decision=route.split(":")[0].split(" (")[0], detail=route[:160])
            fwd = {**body, "model": settings.local.executor_model, "messages": pipeline.executor_messages(messages, context)}
            hdr = {"X-Tanukura-Route": route[:200]}
            try:
                if body.get("stream"):
                    self._relay_stream(fwd, hdr)
                else:
                    r = local.post("/chat/completions", json=fwd)
                    data = r.json()
                    if isinstance(data, dict) and "model" in data:
                        data["model"] = model_id
                    self._json(r.status_code, data, hdr)
            except httpx.HTTPError as exc:
                self._json(503, {"error": {"message": f"local executor (LM Studio) unreachable: {exc}"}}, hdr)

        def _relay_stream(self, fwd: dict, hdr: dict) -> None:
            with local.stream("POST", "/chat/completions", json=fwd) as r:
                self.send_response(r.status_code)
                self.send_header("Content-Type", r.headers.get("content-type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                for k, v in hdr.items():
                    self.send_header(k, v)
                self.end_headers()
                for chunk in r.iter_bytes():
                    if chunk:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((settings.bridge.host, settings.bridge.port), H)
    srv.drain, srv.closing, srv.inflight = drain, closing, inflight  # what the shutdown path reaches for
    return srv
