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
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from tanukura_tensor import activity, pipeline
from tanukura_tensor.config import Settings
from tanukura_tensor.llm import ChatClient

_SYSTEM_REPO_RE = re.compile(
    r"(?:working directory|workspace|cwd|project root)\s*[:=]\s*`?([A-Za-z]:\\[^\r\n`\"'<>|]+|/[^\r\n`\"'<>|\s]+)`?",
    re.IGNORECASE,
)


def bridge_code_sig() -> str:
    """Short fingerprint of the core bridge modules on disk so `services ensure --heal` detects stale PIDs."""
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in ("bridge_openai.py", "pipeline.py", "router.py", "activity.py"):
        p = pkg / name
        try:
            st = p.stat()
            h.update(f"{name}:{st.st_size}:{st.st_mtime_ns};".encode())
        except OSError:
            continue
    return h.hexdigest()[:12]


def _infer_repo_from_messages(messages: list[dict]) -> Path | None:
    """Extract an existing workspace directory mentioned in Code Puppy's system prompt, if any."""
    for m in messages:
        if str(m.get("role") or "").lower() not in ("system", "developer"):
            continue
        content = m.get("content")
        text = content if isinstance(content, str) else ""
        if not text:
            continue
        for match in _SYSTEM_REPO_RE.finditer(text):
            cand = Path(match.group(1).strip().rstrip(".,;"))
            try:
                if cand.is_dir():
                    return cand
            except OSError:
                continue
    return None


def make_bridge(settings: Settings, *, cluster_factory=None, local_transport: httpx.BaseTransport | None = None,
                cluster_ok: bool | None = None, drain_s: float | None = None) -> ThreadingHTTPServer:
    memo = pipeline.ContextMemo()
    conv_memo: dict[str, tuple[float, str]] = {}  # (repo, first_user) -> (ts, context) for mid-tool-loop stability
    sparks_gate = threading.Semaphore(1)          # serialize Sparks calls so parallel sub-agents never stampede
    startup_sig = bridge_code_sig()
    model_id = settings.bridge.model_id
    local = httpx.Client(base_url=settings.local.lmstudio_url.rstrip("/"), timeout=600, transport=local_transport)
    cluster_factory = cluster_factory or (lambda: ChatClient(pipeline.cluster_api(settings), timeout=settings.compiler.timeout_s))
    drain_s = settings.services.drain_s if drain_s is None else drain_s
    inflight = {"n": 0}
    lock = threading.Lock()
    closing = threading.Event()
    active_repo_file = settings.base_dir / "state" / "active_repo.txt"
    active_repo: dict[str, str] = {"path": ""}
    if active_repo_file.is_file():
        try:
            saved = active_repo_file.read_text(encoding="utf-8").strip()
            if saved and Path(saved).is_dir():
                active_repo["path"] = saved
        except OSError:
            pass

    def _set_active_repo(raw: str) -> str:
        cleaned = (raw or "").strip()
        if cleaned and not Path(cleaned).is_dir():
            return ""
        with lock:
            active_repo["path"] = cleaned
        try:
            active_repo_file.parent.mkdir(parents=True, exist_ok=True)
            active_repo_file.write_text(cleaned, encoding="utf-8")
        except OSError:
            pass
        return cleaned

    def _resolve_repo(headers, body: dict, messages: list[dict]) -> Path | None:
        explicit = headers.get("X-Tanukura-Repo") or body.pop("tanukura_repo", None)
        if explicit:
            return Path(explicit)
        with lock:
            live = active_repo["path"]
        if live and Path(live).is_dir():
            return Path(live)
        if settings.bridge.repo_root:
            return Path(settings.bridge.repo_root)
        return _infer_repo_from_messages(messages)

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
                with lock:
                    repo_now = active_repo["path"] or settings.bridge.repo_root
                self._json(
                    200,
                    {
                        "status": "ok",
                        "service": "tanukura-bridge",
                        "pid": os.getpid(),
                        "code_sig": startup_sig,
                        "repo": repo_now,
                    },
                )
            elif self.path.rstrip("/") == "/repo":
                with lock:
                    repo_now = active_repo["path"] or settings.bridge.repo_root
                self._json(200, {"repo": repo_now})
            elif self.path.rstrip("/") == "/perf":
                self._json(200, activity.read(settings).get("perf") or {})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def _discard_body(self) -> None:
            """Read and throw the request body away before replying without using it.

            Replying while the client's bytes are still unread leaves them in the socket's
            receive buffer, and Windows answers that with a reset rather than the reply —
            the caller sees `WinError 10053` instead of the 503 or 404 it was sent. So the
            refusal is only clean once the body has been drained.
            """
            try:
                length = int(self.headers.get("Content-Length", 0) or 0)
            except ValueError:
                length = 0
            if length > 0:
                self.rfile.read(length)

        def do_POST(self):  # noqa: N802
            if closing.is_set():  # draining: refuse new work rather than half-serve it
                self._discard_body()
                self._json(503, {"error": {"message": "bridge is shutting down"}}, {"Connection": "close"})
                return
            if self.path.rstrip("/") == "/repo":
                try:
                    payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                except ValueError:
                    self._json(400, {"error": {"message": "invalid JSON"}})
                    return
                raw_repo = str(payload.get("repo") or "").strip()
                if raw_repo and not Path(raw_repo).is_dir():
                    self._json(400, {"error": {"message": f"not a directory: {raw_repo}"}})
                    return
                saved = _set_active_repo(raw_repo)
                self._json(200, {"repo": saved})
                return
            if self.path.rstrip("/") == "/shutdown":
                self._discard_body()
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    self._json(403, {"error": {"message": "loopback only"}})
                    return
                self._json(200, {"stopping": True}, {"Connection": "close"})

                def _stop() -> None:
                    drain(2.0)
                    self.server.shutdown()

                threading.Thread(target=_stop, name="tanukura-bridge-shutdown", daemon=True).start()
                return
            if self.path.rstrip("/") == "/perf/reset":
                self._discard_body()
                activity.reset_perf(settings)
                self._json(200, {"reset": True})
                return
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._discard_body()
                self._json(404, {"error": {"message": "not found"}})
                return
            _enter()
            try:
                self._chat()
            finally:
                _leave()

        def _run_prepare(
            self, messages: list[dict], repo: Path | None
        ) -> tuple[str | None, str, list[dict] | None]:
            try:
                prep = asyncio.run(_prepare(messages, repo))
            except Exception as exc:  # compile failure: degrade to local, say so
                route = f"direct-local (compile error: {type(exc).__name__})"
                activity.record(settings, "compile", repo=repo.name if repo else "", status="error", detail=route)
                return None, route, None
            route = f"{prep.route.route}: {prep.route.reason}"
            context = prep.context
            if prep.sparks_usage:
                sp_p, sp_c, sp_dt = prep.sparks_usage
                if sp_dt > 0.0 and (sp_p > 0 or sp_c > 0):
                    activity.record_perf(
                        settings,
                        "sparks",
                        prompt_tokens=sp_p,
                        completion_tokens=sp_c,
                        elapsed_s=sp_dt,
                    )
            if prep.report:  # the drawer's "compile" line
                rep = prep.report
                raw_chunks = getattr(rep, "chunks", 0)
                chunk_count = raw_chunks if isinstance(raw_chunks, int) else len(raw_chunks or ())
                activity.record(
                    settings,
                    "compile",
                    repo=repo.name if repo else "",
                    chunks=chunk_count,
                    errors=len(rep.errors),
                    degraded=rep.degraded,
                    status="degraded" if rep.degraded or rep.errors else "ok",
                )
            elif prep.route.route in ("sparks-analyze", "sparks-summarize"):
                activity.record(
                    settings,
                    "compile",
                    repo=repo.name if repo else "chat",
                    chunks=1,
                    errors=0,
                    degraded=0,
                    status="ok",
                    mode=prep.route.route,
                )
            return context, route, prep.trimmed_messages

        def _write_chunk(self, data: bytes) -> None:
            if data:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

        def _try_heal_lmstudio(self) -> bool:
            """Best-effort self-heal if local LM Studio server stopped mid-session."""
            if local_transport is not None:
                return False  # never shell out during mocked unit tests
            lms = Path(settings.local.lms_exe) if settings.local.lms_exe else None
            if not lms or not lms.is_file():
                return False
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.run(
                    [str(lms), "server", "start"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=8.0,
                    check=False,
                    creationflags=flags,
                )
                return proc.returncode == 0
            except Exception:  # noqa: BLE001
                return False

        def _dispatch_local(self, fwd: dict, hdr: dict, *, is_stream: bool, stream_started: bool, prompt_est: int) -> None:
            if is_stream:
                self._relay_stream(fwd, hdr, headers_sent=stream_started, prompt_est=prompt_est)
                return
            t0 = time.monotonic()
            r = local.post("/chat/completions", json=fwd)
            dt = max(0.001, time.monotonic() - t0)
            data = r.json()
            if isinstance(data, dict):
                if "model" in data:
                    data["model"] = model_id
                if r.status_code == 200:
                    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                    p_tok = int(usage.get("prompt_tokens") or prompt_est)
                    choices = data.get("choices") or []
                    out_txt = ""
                    if choices and isinstance(choices[0], dict):
                        out_txt = pipeline._msg_text((choices[0].get("message") or {}).get("content"))
                    c_tok = int(usage.get("completion_tokens") or max(1, pipeline.estimate_tokens(out_txt)))
                    activity.record_perf(
                        settings, "local", prompt_tokens=p_tok, completion_tokens=c_tok, elapsed_s=dt
                    )
            self._json(r.status_code, data, hdr)

        def _chat(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                self._json(400, {"error": {"message": "invalid JSON"}})
                return
            messages = body.get("messages") or []
            repo = _resolve_repo(self.headers, body, messages)
            key = memo.key(messages, repo)
            first_user = next((pipeline._text([m]) for m in messages if m.get("role") == "user"), "")
            conv_key = f"{repo}\0{first_user}"
            last_role = str(messages[-1].get("role") or "").lower() if messages else ""
            context, route, trimmed_msgs = memo.get(key), "memo", None
            stream_started = False

            # During rapid inner tool-calling bursts (`last_role == "tool"`), reuse the conversation's
            # warm Sparks context for up to 30s so every `write_file` doesn't bust the 5060 Ti's KV
            # prefix cache or stack concurrent Sparks calls (`3 run` queue contention).
            if context is None and last_role == "tool":
                with lock:
                    cached = conv_memo.get(conv_key)
                if cached is not None and (time.monotonic() - cached[0]) <= 30.0:
                    context = cached[1]
                    route = "memo"

            # Even when the repo pack is memoized, if the conversation grew past the threshold
            # across many tool turns, let Sparks summarize older turns so the 5060 Ti stays snappy!
            conv_est = pipeline.estimate_tokens(pipeline._text(messages))
            thr_val, _ = pipeline.decide(
                "", 0, 0, settings.router, settings.base_dir, cluster_ok=False, has_repo=False
            ).threshold, ""
            force_compress = context is not None and conv_est >= thr_val and len(messages) >= 8

            if context is None or force_compress:
                if body.get("stream"):
                    # Run Sparks off-thread (serialized via sparks_gate); if >1.5s, send SSE keepalives.
                    box: dict[str, object] = {}
                    done = threading.Event()

                    def _bg() -> None:
                        try:
                            with sparks_gate:
                                box["res"] = self._run_prepare(messages, repo)
                        finally:
                            done.set()

                    threading.Thread(target=_bg, name="tanukura-prepare", daemon=True).start()
                    if not done.wait(1.5):
                        stream_started = True
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("X-Tanukura-Route", "sparks: analyzing / compiling on sparks")
                        self.end_headers()
                        while not done.wait(2.0):
                            self._write_chunk(b": tanukura-sparks-compiling\n\n")
                    context, route, trimmed_msgs = box.get("res", (None, "direct-local", None))  # type: ignore[assignment]
                else:
                    with sparks_gate:
                        context, route, trimmed_msgs = self._run_prepare(messages, repo)
                if context and not route.startswith("sparks-summarize"):
                    memo.put(key, context)
                    with lock:
                        conv_memo[conv_key] = (time.monotonic(), context)
                        if len(conv_memo) > 32:
                            conv_memo.pop(next(iter(conv_memo)))

            activity.record(settings, "route", decision=route.split(":")[0].split(" (")[0], detail=route[:160])
            exec_msgs = trimmed_msgs if trimmed_msgs is not None else messages
            fwd = {**body, **pipeline.executor_body(settings, exec_msgs, context)}
            hdr = {"X-Tanukura-Route": route[:200]}
            prompt_est = pipeline.estimate_tokens(pipeline._text(fwd.get("messages") or []))
            is_stream = bool(body.get("stream"))
            try:
                self._dispatch_local(fwd, hdr, is_stream=is_stream, stream_started=stream_started, prompt_est=prompt_est)
            except httpx.ConnectError as exc:
                # Self-heal once if LM Studio server died mid-session.
                if self._try_heal_lmstudio():
                    try:
                        self._dispatch_local(
                            fwd, hdr, is_stream=is_stream, stream_started=stream_started, prompt_est=prompt_est
                        )
                        return
                    except httpx.HTTPError as retry_exc:
                        exc = retry_exc  # type: ignore[assignment]
                if stream_started:
                    err_evt = json.dumps({"error": {"message": f"local executor (LM Studio) unreachable: {exc}"}}).encode()
                    self._write_chunk(b"data: " + err_evt + b"\n\ndata: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    self._json(503, {"error": {"message": f"local executor (LM Studio) unreachable: {exc}"}}, hdr)
            except httpx.HTTPError as exc:
                if stream_started:
                    err_evt = json.dumps({"error": {"message": f"local executor (LM Studio) unreachable: {exc}"}}).encode()
                    self._write_chunk(b"data: " + err_evt + b"\n\ndata: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    self._json(503, {"error": {"message": f"local executor (LM Studio) unreachable: {exc}"}}, hdr)

        def _relay_stream(
            self, fwd: dict, hdr: dict, *, headers_sent: bool = False, prompt_est: int = 0
        ) -> None:
            t0 = time.monotonic()
            first_tok_at: float | None = None
            stream_chunks = 0
            stream_chars = 0
            usage_p = 0
            usage_c = 0
            carry = b""
            with local.stream("POST", "/chat/completions", json=fwd) as r:
                if headers_sent and r.status_code >= 400:
                    raw = r.read().decode("utf-8", errors="replace").strip()
                    err_evt = json.dumps({"error": {"code": r.status_code, "message": raw or f"HTTP {r.status_code}"}}).encode()
                    self._write_chunk(b"data: " + err_evt + b"\n\ndata: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                if not headers_sent:
                    self.send_response(r.status_code)
                    self.send_header("Content-Type", r.headers.get("content-type", "text/event-stream"))
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    for k, v in hdr.items():
                        self.send_header(k, v)
                    self.end_headers()
                for chunk in r.iter_bytes():
                    self._write_chunk(chunk)
                    if r.status_code == 200 and chunk:
                        buf = carry + chunk
                        lines = buf.split(b"\n")
                        carry = lines.pop()
                        for raw_line in lines:
                            line = raw_line.strip()
                            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                                continue
                            try:
                                ev = json.loads(line[6:])
                            except ValueError:
                                continue
                            if isinstance(ev, dict):
                                u = ev.get("usage")
                                if isinstance(u, dict):
                                    usage_p = int(u.get("prompt_tokens") or usage_p)
                                    usage_c = int(u.get("completion_tokens") or usage_c)
                                chs = ev.get("choices") or []
                                if chs and isinstance(chs[0], dict):
                                    delta = chs[0].get("delta") or {}
                                    if isinstance(delta, dict):
                                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                                        tcs = delta.get("tool_calls") or []
                                        if piece or tcs:
                                            if first_tok_at is None:
                                                first_tok_at = time.monotonic()
                                            stream_chunks += 1
                                            stream_chars += len(str(piece)) + (len(json.dumps(tcs)) if tcs else 0)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                if r.status_code == 200 and (usage_c > 0 or stream_chunks > 0):
                    t_end = time.monotonic()
                    total_dt = max(0.001, t_end - t0)
                    ttft_s = max(0.0, (first_tok_at - t0)) if first_tok_at is not None else 0.0
                    c_tok = usage_c or max(stream_chunks, stream_chars // 4)
                    activity.record_perf(
                        settings,
                        "local",
                        prompt_tokens=usage_p or prompt_est,
                        completion_tokens=c_tok,
                        elapsed_s=total_dt,
                        ttft_s=ttft_s if ttft_s < total_dt else 0.0,
                    )

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((settings.bridge.host, settings.bridge.port), H)
    srv.drain, srv.closing, srv.inflight = drain, closing, inflight  # what the shutdown path reaches for
    return srv
