"""Read-only probes shared by targets/monitor: HTTP GET, TCP listen check, ssh.

Every probe is bounded by a short timeout and returns None/False on failure
rather than raising, so a dead GB10 node never stalls the monitor or the drawer.
Subprocesses are started hidden on Windows (CREATE_NO_WINDOW).
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
from urllib.parse import urlparse

import httpx

HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_hidden(argv: list[str], timeout: float = 10.0, input_text: str | None = None) -> subprocess.CompletedProcess[str] | None:
    """Run a command with no console window; None if it can't start or times out.

    stdin is sent as raw UTF-8 bytes: text mode on Windows would turn LF into
    CRLF, which breaks `bash -s` on the GB10 nodes.
    """
    try:
        done = subprocess.run(argv, capture_output=True, timeout=timeout, check=False,
                              input=input_text.encode() if input_text is not None else None, creationflags=HIDDEN)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return subprocess.CompletedProcess(done.args, done.returncode, done.stdout.decode("utf-8", "replace"),
                                       done.stderr.decode("utf-8", "replace"))


def get_json(url: str, timeout: float = 3.0) -> dict | list | None:
    try:
        r = httpx.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError):
        return None


def get_text(url: str, timeout: float = 3.0) -> str | None:
    try:
        r = httpx.get(url, timeout=timeout)
        r.raise_for_status()
        return r.text
    except httpx.HTTPError:
        return None


def port_listening(host: str, port: int, timeout: float = 1.5) -> bool:
    """True when something accepts TCP on host:port (an existing server)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def host_of(url: str) -> str:
    return urlparse(url).hostname or ""


def api_root(api: str) -> str:
    """http://h:p/v1 -> http://h:p (where /health and /metrics live)."""
    return re.sub(r"/v1/?$", "", api.rstrip("/"))


def ssh(target: str, script: str, timeout: float = 8.0) -> str | None:
    """Run a bash script on a host via key-based ssh (BatchMode: never prompts).

    The script goes over stdin with LF endings so Windows CRLF never leaks in.
    """
    if not target:
        return None
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", target, "bash", "-s"]
    done = run_hidden(argv, timeout=timeout, input_text=script.replace("\r", ""))
    if done is None or done.returncode != 0:
        return None
    return done.stdout


# --- Prometheus text ---------------------------------------------------------

_METRIC = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf|-Inf)\s*$")


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum samples per metric name (labels collapsed). Histograms keep _sum/_count."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC.match(line.strip())
        if not m or m.group(1).endswith("_bucket"):
            continue
        try:
            val = float(m.group(3))
        except ValueError:
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + val
    return out


def _first(metrics: dict[str, float], *names: str) -> float | None:
    for n in names:
        if n in metrics:
            return metrics[n]
    return None


def summarize_engine_metrics(metrics: dict[str, float]) -> dict:
    """Normalise vLLM V1 and TensorFold metric names into one small dict.

    Prefix-cache rate is computed from hits/queries counters (V1 dropped the
    old gpu_prefix_cache_hit_rate gauge); TensorFold exposes no prefix counters, so
    it stays None there. Speculative (MTP) acceptance is accepted/drafted, lifetime.
    """
    hits = _first(metrics, "vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits",
                  "tensorfold:prefix_cache_hits_total")
    queries = _first(metrics, "vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries",
                     "tensorfold:prefix_cache_queries_total")
    drafted = _first(metrics, "vllm:spec_decode_num_draft_tokens_total", "tensorfold:mtp_drafted_total")
    accepted = _first(metrics, "vllm:spec_decode_num_accepted_tokens_total", "tensorfold:mtp_accepted_total")
    kv = _first(metrics, "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "tensorfold:kv_cache_usage_ratio")
    return {
        "running": _first(metrics, "vllm:num_requests_running", "tensorfold:requests_running"),
        "waiting": _first(metrics, "vllm:num_requests_waiting", "tensorfold:requests_waiting"),
        "kv_usage": kv,
        "prefix_cache_hits": hits,
        "prefix_cache_queries": queries,
        "prefix_cache_hit_rate": (hits / queries) if hits is not None and queries else None,
        "prompt_tokens_total": _first(metrics, "vllm:prompt_tokens_total", "tensorfold:prompt_tokens_total"),
        "generation_tokens_total": _first(metrics, "vllm:generation_tokens_total", "tensorfold:generation_tokens_total"),
        "generation_tokens_running": _first(metrics, "tensorfold:generation_tokens_running"),
        "spec_accept_rate": (accepted / drafted) if accepted is not None and drafted else None,
    }


def served_models(api: str, timeout: float = 3.0) -> list[str] | None:
    data = get_json(api.rstrip("/") + "/models", timeout=timeout)
    if not isinstance(data, dict):
        return None
    return [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]


def dumps(obj: object) -> str:
    return json.dumps(obj, indent=2, default=str, sort_keys=True)


IS_WINDOWS = sys.platform == "win32"
