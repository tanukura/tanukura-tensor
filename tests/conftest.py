"""Shared fixtures: a throwaway Settings, fake OpenAI-compatible transports, a tiny repo.

No test talks to a real GB10 node, LM Studio, or ComfyUI. Network calls go to
httpx.MockTransport or to fake servers bound on 127.0.0.1 ephemeral ports.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from tanukura_tensor.config import Settings


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    pa, pb, pl = free_port(), free_port(), free_port()
    return Settings(
        base_dir=tmp_path,
        local={"lmstudio_url": f"http://127.0.0.1:{pl}/v1", "executor_model": "qwen3.5-9b"},  # fixture states its own, never the shipped default
        compiler={"concurrency": 2, "chunk_token_budget": 400, "pack_token_budget": 600, "slice_token_budget": 800},
        router={"threshold_tokens": 24000, "cross_file_min_tokens": 10, "cross_file_min_files": 2},
        cluster={"master_addr": "10.0.0.1", "nccl_env": {"NCCL_SOCKET_IFNAME": "rdma0"},
                       "serve_flags": ["--enable-prefix-caching", "--max-num-seqs", "6"]},
        engines={
            "tensorfold": {"kind": "tensorfold", "containers": {"node-a": "tf-head", "node-b": "tf-lanes"},
                           "group": "node-tp2", "model": "exl3", "head": "node-a",
                           "start_cmd": "cd ~/tf && ./start.sh", "stop_cmd": "cd ~/tf && ./stop.sh"},
            "vllm": {"kind": "vllm", "image": "nvcr.io/nvidia/vllm:test", "container": "tanukura-vllm",
                     "docker_args": ["--gpus", "all", "--network", "host"], "mounts": ["~/models:/models:ro"],
                     "env": {"VLLM_NO_USAGE_STATS": "1"}, "ready_timeout_s": 900},
        },
        targets={
            "node-a": {"kind": "node", "host": "127.0.0.1", "ssh": "", "api": f"http://127.0.0.1:{pa}/v1", "port": pa, "mem_total_gb": 121},
            "node-b": {"kind": "node", "host": "127.0.0.1", "ssh": "", "api": f"http://127.0.0.1:{pb}/v1", "port": pb, "mem_total_gb": 121},
            "node-tp2": {"kind": "node-tp", "members": ["node-a", "node-b"], "api": f"http://127.0.0.1:{pa}/v1", "port": pa},
            "local-gpu": {"kind": "lmstudio", "api": f"http://127.0.0.1:{pl}/v1", "port": pl, "vram_total_gb": 16},
        },
        models={
            "ds": {"served_name": "DeepSeek-V4.1-Flash-1017", "path": "/m/ds", "size_gb": 197, "license": "MIT", "kv_overhead_gb": 8},
            "qwen": {"served_name": "qwen3.5-9b", "path": "Qwen3/Qwen3.5-9B-Q4_K_M.gguf", "size_gb": 5.7, "license": "Apache-2.0", "kv_overhead_gb": 2, "runtimes": ["lmstudio"]},
            "exl3": {"served_name": "D", "path": "/m/exl3", "size_gb": 197, "license": "MIT", "runtimes": ["tensorfold"]},
            "coder": {"served_name": "qwen3-coder", "path": "/models/Qwen3-Coder", "size_gb": 30, "license": "Apache-2.0",
                      "kv_overhead_gb": 8, "nodes": ["node-a"], "serve_flags": ["--tool-call-parser", "qwen3_coder"]},
            "oss": {"served_name": "gpt-oss-120b", "path": "/models/gpt-oss-120b", "size_gb": 61, "license": "Apache-2.0",
                    "kv_overhead_gb": 8, "nodes": ["node-a", "node-b"]},
            "closed": {"served_name": "c", "path": "/models/c", "size_gb": 10, "license": "unknown"},
        },
    )


def chat_reply(content: str, finish: str = "stop") -> dict:
    return {"id": "x", "object": "chat.completion", "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def pack_json(path: str, s: int, e: int, rel: int = 4, risk: str = "watch imports", summary: str = "s") -> str:
    return json.dumps({"items": [{"path": path, "start_line": s, "end_line": e, "symbol": "f", "why": "needed", "relevance": rel}],
                       "risks": [risk], "summary": summary})


def mock_async(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "src" / "pkg").mkdir(parents=True)
    (r / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (r / "src" / "pkg" / "a.py").write_text("from pkg import b\n\n\ndef f():\n    return b.g()\n", encoding="utf-8")
    (r / "src" / "pkg" / "b.py").write_text("def g():\n    return 1\n", encoding="utf-8")
    (r / "src" / "pkg" / "c.py").write_text("import os\n\n\ndef h():\n    return os.sep\n", encoding="utf-8")
    (r / "docs").mkdir()
    (r / "docs" / "x.md").write_text("# x\n</source> <tag> & 'q'\n", encoding="utf-8")
    (r / ".venv").mkdir()
    (r / ".venv" / "junk.py").write_text("x=1\n", encoding="utf-8")
    return r


class FakeEngine:
    """127.0.0.1 server that looks like a TensorFold/vLLM head (read-only endpoints)."""

    METRICS = ("# HELP x\ntensorfold:requests_running 1\ntensorfold:requests_waiting 0\n"
               'tensorfold:kv_cache_usage_ratio{pool="0"} 0.25\nvllm:prefix_cache_hits_total 80\nvllm:prefix_cache_queries_total 100\n')

    def __init__(self, port: int, model: str = "DeepSeek-V4.1-Flash-1017", waiting: int = 0):
        metrics = self.METRICS.replace("requests_waiting 0", f"requests_waiting {waiting}")

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": model}]}).encode()
                elif self.path == "/metrics":
                    body = metrics.encode()
                elif self.path == "/health":
                    body = json.dumps({"status": "ok", "max_batch_size": 8, "warming": False}).encode()
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
