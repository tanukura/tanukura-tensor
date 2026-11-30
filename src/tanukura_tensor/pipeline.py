"""route -> compile -> execute, shared by the CLI, the OpenAI bridge and MCP.

Network clients are injected (`node`, `local`) so tests drive everything with
fake transports and nothing ever reaches the real GB10 nodes.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from tanukura_tensor import probes
from tanukura_tensor.compiler import CompileReport, collect_files, compile_repo, estimate_tokens
from tanukura_tensor.config import Settings
from tanukura_tensor.index_cache import IndexCache, git_blob_hash
from tanukura_tensor.llm import ChatClient
from tanukura_tensor.router import Route, decide

EXECUTOR_PREAMBLE = ("You are a fast local coding agent. A larger model already read the repository and "
                     "selected the exact source ranges below. Trust <source> blocks (they are verbatim from disk, "
                     "with line numbers); use <context_pack> for where to look and what can break.")


def _text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts += [p.get("text", "") for p in c if isinstance(p, dict)]
    return "\n".join(parts)


def last_user_task(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return _text([m])
    return ""


def mentioned_files(text: str, files: dict[str, bytes]) -> int:
    names = set(re.findall(r"[\w./\\-]+\.\w{1,5}", text))
    return sum(1 for p in files if p in names or p.rsplit("/", 1)[-1] in names)


def cluster_available(settings: Settings, timeout: float = 2.0) -> bool:
    """GB10 node head serves the compiler model and nothing is queued."""
    api = settings.targets.get("node-tp2") or next((t for t in settings.targets.values() if t.kind != "lmstudio"), None)
    if api is None:
        return False
    models = probes.served_models(api.api, timeout=timeout) or []
    if settings.compiler.model not in models:
        return False
    text = probes.get_text(probes.api_root(api.api) + "/metrics", timeout=timeout)
    waiting = probes.summarize_engine_metrics(probes.parse_prometheus(text)).get("waiting") if text else None
    return not waiting


def cluster_api(settings: Settings) -> str:
    t = settings.targets.get("node-tp2") or next(t for t in settings.targets.values() if t.kind != "lmstudio")
    return t.api


@dataclass
class Prepared:
    route: Route
    report: CompileReport | None
    context: str | None


async def prepare(settings: Settings, messages: list[dict], repo: Path | None, *, node: ChatClient | None,
                  cluster_ok: bool | None = None, cache: IndexCache | None = None) -> Prepared:
    task = last_user_task(messages)
    conv = estimate_tokens(_text(messages))
    files = collect_files(repo) if repo and repo.is_dir() else {}
    repo_tokens = sum(len(b) for b in files.values()) // 4 if files else 0
    ok = bool(files) and (cluster_available(settings) if cluster_ok is None else cluster_ok) and node is not None
    route = decide(task, conv, mentioned_files(task, files), settings.router, settings.base_dir,
                   repo_tokens=repo_tokens, cluster_ok=ok)
    if route.route != "cluster-pack":
        return Prepared(route, None, None)
    report = await compile_repo(repo, task, node, settings.compiler, cache=cache)
    return Prepared(route, report, report.context)


def executor_messages(messages: list[dict], context: str | None) -> list[dict]:
    if not context:
        return list(messages)
    return [{"role": "system", "content": f"{EXECUTOR_PREAMBLE}\n\n{context}"}, *messages]


class ContextMemo:
    """Reuse one compiled context for every turn of the same conversation (LRU)."""

    def __init__(self, size: int = 16):
        self.size, self.data = size, OrderedDict()

    @staticmethod
    def key(messages: list[dict], repo: Path | None) -> str:
        first = next((_text([m]) for m in messages if m.get("role") == "user"), "")
        return hashlib.sha256(f"{repo}\0{first}".encode()).hexdigest()

    def get(self, k: str) -> str | None:
        if k in self.data:
            self.data.move_to_end(k)
        return self.data.get(k)

    def put(self, k: str, v: str) -> None:
        self.data[k] = v
        self.data.move_to_end(k)
        while len(self.data) > self.size:
            self.data.popitem(last=False)


SUMMARY_PROMPT = "Summarize this file in one line (<= 25 words): its purpose and key symbols. No code."


async def summarize_stale(repo: Path, cache: IndexCache, node: ChatClient, model: str, concurrency: int,
                          *, params: dict | None = None) -> int:
    """Batch indexer: one short GB10 node call per changed file, cached by blob hash.

    `params` is extra request body (tensor.toml [index].request_params); with a thinking
    model, chat_template_kwargs={thinking=false} keeps the 96-token budget for the answer.
    """
    files = collect_files(repo)
    stale = cache.stale(files)
    sem = asyncio.Semaphore(concurrency)

    async def one(p: str) -> None:
        async with sem:
            res = await node.chat(model, [{"role": "system", "content": SUMMARY_PROMPT},
                                           {"role": "user", "content": f"{p}\n\n{files[p].decode('utf-8', 'replace')[:20000]}"}],
                                   temperature=0.0, max_tokens=96, **(params or {}))
            if res.content and res.finish_reason != "length":
                cache.put(git_blob_hash(files[p]), p, " ".join(res.content.split())[:240], model)

    results = await asyncio.gather(*(one(p) for p in stale), return_exceptions=True)
    return sum(1 for r in results if not isinstance(r, Exception))
