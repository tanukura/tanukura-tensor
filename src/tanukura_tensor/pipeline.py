"""route -> compile -> execute, shared by the CLI, the OpenAI bridge and MCP.

Network clients are injected (`node`, `local`) so tests drive everything with
fake transports and nothing ever reaches the real GB10 nodes.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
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

ANALYST_PROMPT = (
    "You are the Senior Architect running on the GB10 Sparks TP cluster in a 3-tier hybrid coding stack. "
    "A fast local coding model (RTX 5060 Ti) will execute the actual edits and tool calls next. "
    "Produce a concise, high-signal engineering blueprint (<= 300 words): "
    "1) Core architecture & file layout, 2) Key invariants & edge cases, 3) Exact ordered next actions. "
    "No boilerplate, no full file dumps — only crisp technical direction."
)

SUMMARIZE_PROMPT = (
    "You are the Long-Context Summarizer running on the GB10 Sparks TP cluster. "
    "Compress the earlier coding session turns into a dense, lossless technical handoff (<= 300 words) "
    "for the fast local executor: 1) Goal, 2) Files created/modified & current state, "
    "3) Key decisions & constraints, 4) Open bugs/next steps. Preserve exact file paths and symbol names."
)

_FP_IGNORE = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build"})


def repo_fingerprint(repo: Path | None) -> str:
    """Fast O(files) workspace fingerprint so `ContextMemo` invalidates whenever the 5060 Ti edits files."""
    if repo is None or not repo.is_dir():
        return ""
    count = 0
    total_size = 0
    max_mtime = 0
    try:
        for root, dirs, filenames in os.walk(repo):
            dirs[:] = [d for d in dirs if d not in _FP_IGNORE]
            for fn in filenames:
                p = os.path.join(root, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                count += 1
                total_size += st.st_size
                if st.st_mtime_ns > max_mtime:
                    max_mtime = st.st_mtime_ns
                if count >= 4000:
                    break
            if count >= 4000:
                break
    except OSError:
        return ""
    return f"{count}:{total_size}:{max_mtime}"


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


def _cluster_target(settings: Settings):
    """The TP pair if the config declares one, else the first plain node.

    Looked up by `kind`, not by key: tensor.toml names the pair `spark-tp2` while the
    test fixtures use `node-tp2`, and "first non-lmstudio target" silently picked a worker.
    """
    ts = list(settings.targets.values())
    return next((t for t in ts if t.kind == "node-tp"), None) or next((t for t in ts if t.kind == "node"), None)


_CLUSTER_FAIL_CACHE: dict[str, float] = {}  # api_url -> monotonic ts until next retry (fast-fail backoff)


def cluster_available(settings: Settings, timeout: float = 2.0) -> bool:
    """GB10 node head serves the compiler model and nothing is queued (with 10s offline backoff)."""
    api = _cluster_target(settings)
    if api is None:
        return False
    now = time.monotonic()
    retry_after = _CLUSTER_FAIL_CACHE.get(api.api, 0.0)
    if now < retry_after:
        return False
    models = probes.served_models(api.api, timeout=timeout) or []
    if settings.compiler.model not in models:
        _CLUSTER_FAIL_CACHE[api.api] = now + 10.0
        return False
    _CLUSTER_FAIL_CACHE.pop(api.api, None)
    text = probes.get_text(probes.api_root(api.api) + "/metrics", timeout=timeout)
    waiting = probes.summarize_engine_metrics(probes.parse_prometheus(text)).get("waiting") if text else None
    return not waiting


def cluster_api(settings: Settings) -> str:
    t = _cluster_target(settings)
    return t.api if t else ""


@dataclass
class Prepared:
    route: Route
    report: CompileReport | None
    context: str | None
    trimmed_messages: list[dict] | None = None
    sparks_usage: tuple[int, int, float] | None = None  # (prompt_tokens, completion_tokens, elapsed_s)


async def _sparks_analyze(settings: Settings, task: str, files: dict[str, bytes],
                          messages: list[dict], node: ChatClient) -> tuple[str | None, tuple[int, int, float]]:
    """Run a fast deep-analytics / architectural brief on the GB10 Sparks TP model."""
    file_list = "\n".join(sorted(files.keys())[:80]) if files else "(empty / greenfield workspace)"
    recent = "\n".join(
        f"[{m.get('role', 'user')}]: {_msg_text(m.get('content'))[:1200]}"
        for m in messages[-4:]
    )
    user_payload = f"WORKSPACE FILES:\n{file_list}\n\nRECENT CONTEXT:\n{recent}\n\nCURRENT TASK:\n{task}"
    params = dict(settings.compiler.request_params)
    t0 = time.monotonic()
    res = await node.chat(
        settings.compiler.model,
        [{"role": "system", "content": ANALYST_PROMPT}, {"role": "user", "content": user_payload}],
        temperature=0.0,
        max_tokens=280,
        **params,
    )
    dt = max(0.001, time.monotonic() - t0)
    p_tok = int(getattr(res, "prompt_tokens", 0) or estimate_tokens(ANALYST_PROMPT + user_payload))
    c_tok = int(getattr(res, "completion_tokens", 0) or estimate_tokens(res.content or ""))
    text = (res.content or "").strip()
    if not text:
        return None, (p_tok, c_tok, dt)
    return f"<sparks_analysis model=\"{settings.compiler.model}\">\n{text}\n</sparks_analysis>", (p_tok, c_tok, dt)


async def _sparks_summarize(settings: Settings, messages: list[dict],
                            node: ChatClient) -> tuple[str | None, list[dict] | None, tuple[int, int, float]]:
    """Summarize older conversation turns on Sparks so the 5060 Ti stays fast and crisp."""
    non_sys = [m for m in messages if str(m.get("role") or "").lower() not in ("system", "developer")]
    if len(non_sys) < 6:
        return None, None, (0, 0, 0.0)
    older = non_sys[:-4]
    keep_recent = list(non_sys[-4:])
    # Never leave an orphaned `tool` result at the front of `keep_recent` without its `assistant` call.
    while keep_recent and str(keep_recent[0].get("role") or "").lower() == "tool":
        older.append(keep_recent.pop(0))
    # Qwen3/Bonsai Jinja templates raise `No user query found in messages.` if no `user` message remains.
    if not any(str(m.get("role") or "").lower() == "user" and _msg_text(m.get("content")).strip() for m in keep_recent):
        last_user = next(
            (m for m in reversed(older) if str(m.get("role") or "").lower() == "user" and _msg_text(m.get("content")).strip()),
            None,
        )
        if last_user is not None:
            keep_recent = [last_user, *keep_recent]
    sys_msgs = [m for m in messages if str(m.get("role") or "").lower() in ("system", "developer")]
    transcript = "\n\n".join(
        f"[{m.get('role', 'user')}]: {_msg_text(m.get('content'))[:2500]}"
        for m in older
    )[:48000]
    params = dict(settings.compiler.request_params)
    t0 = time.monotonic()
    res = await node.chat(
        settings.compiler.model,
        [{"role": "system", "content": SUMMARIZE_PROMPT}, {"role": "user", "content": transcript}],
        temperature=0.0,
        max_tokens=320,
        **params,
    )
    dt = max(0.001, time.monotonic() - t0)
    p_tok = int(getattr(res, "prompt_tokens", 0) or estimate_tokens(SUMMARIZE_PROMPT + transcript))
    c_tok = int(getattr(res, "completion_tokens", 0) or estimate_tokens(res.content or ""))
    text = (res.content or "").strip()
    if not text:
        return None, None, (p_tok, c_tok, dt)
    summary_block = f"<conversation_summary model=\"{settings.compiler.model}\">\n{text}\n</conversation_summary>"
    return summary_block, [*sys_msgs, *keep_recent], (p_tok, c_tok, dt)


async def prepare(settings: Settings, messages: list[dict], repo: Path | None, *, node: ChatClient | None,
                  cluster_ok: bool | None = None, cache: IndexCache | None = None) -> Prepared:
    task = last_user_task(messages)
    conv = estimate_tokens(_text(messages))
    files = collect_files(repo) if repo and repo.is_dir() else {}
    repo_tokens = sum(len(b) for b in files.values()) // 4 if files else 0
    ok = (cluster_available(settings) if cluster_ok is None else cluster_ok) and node is not None
    route = decide(task, conv, mentioned_files(task, files), settings.router, settings.base_dir,
                   repo_tokens=repo_tokens, cluster_ok=ok, has_repo=bool(files), message_count=len(messages))
    if route.route == "cluster-pack":
        t0 = time.monotonic()
        report = await compile_repo(repo, task, node, settings.compiler, cache=cache)
        dt = max(0.001, time.monotonic() - t0)
        p_tok = int(getattr(report, "prompt_tokens", 0) or repo_tokens or conv)
        c_tok = int(getattr(report, "completion_tokens", 0) or estimate_tokens(report.context or ""))
        context = report.context
        trimmed: list[dict] | None = None
        if conv >= route.threshold and len(messages) >= 8:
            sum_blk, trimmed_msgs, (sp, sc, sdt) = await _sparks_summarize(settings, messages, node)
            if sum_blk:
                context = f"{sum_blk}\n\n{context}" if context else sum_blk
                trimmed = trimmed_msgs
                p_tok += sp
                c_tok += sc
                dt += sdt
        return Prepared(route, report, context, trimmed_messages=trimmed, sparks_usage=(p_tok, c_tok, dt))
    if route.route == "sparks-analyze":
        ctx, usage = await _sparks_analyze(settings, task, files, messages, node)
        return Prepared(route, None, ctx, sparks_usage=usage)
    if route.route == "sparks-summarize":
        sum_blk, trimmed_msgs, usage = await _sparks_summarize(settings, messages, node)
        return Prepared(route, None, sum_blk, trimmed_messages=trimmed_msgs, sparks_usage=usage)
    return Prepared(route, None, None)


def _msg_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def _normalize_msg_content(msg: dict) -> dict:
    """Flatten text-only list `content` (`[{"type": "text", "text": "..."}]`) into plain `str`.

    Qwen3/Bonsai's Jinja chat template tests `message.content is string` when locating the
    last user query — leaving text-only OpenAI content parts as a list causes a 500
    `Jinja Exception: No user query found in messages.` even when a user message is present!
    Multimodal lists (containing `image_url` / non-text parts) are preserved untouched.
    """
    content = msg.get("content")
    if isinstance(content, list):
        if all(isinstance(p, dict) and p.get("type") == "text" for p in content):
            return {**msg, "content": "\n".join(str(p.get("text") or "") for p in content)}
    return msg


def executor_messages(messages: list[dict], context: str | None) -> list[dict]:
    """Normalize messages for strict local Jinja templates (Qwen3 / Bonsai) & max KV prefix cache hits.

    1. Keep the static client `system`/`developer` instructions FIRST and append any dynamic Sparks
       `context` AT THE END of the single leading `system` message — preserves LM Studio's LCP KV
       prefix cache across turns (slashing 5060 Ti TTFT) and prevents `System message must be at the beginning.`.
    2. Flatten text-only list `content` blocks to plain `str` and guarantee at least one non-empty
       `user` string query exists (prevents `No user query found in messages.`).
    """
    sys_parts: list[str] = []
    rest: list[dict] = []
    for msg in messages:
        role = str(msg.get("role") or "").lower()
        if role in ("system", "developer"):
            txt = _msg_text(msg.get("content"))
            if txt:
                sys_parts.append(txt)
        else:
            rest.append(_normalize_msg_content(msg))
    if context:
        sys_parts.append(f"{EXECUTOR_PREAMBLE}\n\n{context}")

    def _is_user_query(m: dict) -> bool:
        if str(m.get("role") or "").lower() != "user":
            return False
        content = m.get("content")
        if not isinstance(content, str):
            return False
        txt = content.strip()
        return bool(txt) and not (txt.startswith("<tool_response>") and txt.endswith("</tool_response>"))

    if not any(_is_user_query(m) for m in rest):
        rest = [{"role": "user", "content": "Continue with the current task based on the instructions and context above."}, *rest]
    if not sys_parts:
        return rest
    return [{"role": "system", "content": "\n\n".join(sys_parts)}, *rest]


def executor_params(settings: Settings) -> dict:
    """Extra body for executor calls: engine quirks such as reasoning_effort="none".

    A thinking model spends the whole `max_tokens` budget reasoning and returns empty
    `content` — measured at ~100 s/turn on bonsai-27b, versus 0.5 s with effort off.
    """
    return dict(settings.local.request_params)


def executor_body(settings: Settings, messages: list[dict], context: str | None = None) -> dict:
    """The forwarded body for the local executor: model, messages and configured quirks.

    Configured quirks win over the caller's, so a client cannot accidentally reintroduce
    a thinking model's reasoning on every turn.
    """
    return {**executor_params(settings), "model": settings.local.executor_model,
            "messages": executor_messages(messages, context)}


class ContextMemo:
    """Reuse one compiled context for every turn of the same conversation (LRU)."""

    def __init__(self, size: int = 16):
        self.size, self.data = size, OrderedDict()

    @staticmethod
    def key(messages: list[dict], repo: Path | None) -> str:
        first = next((_text([m]) for m in messages if m.get("role") == "user"), "")
        fp = repo_fingerprint(repo)
        return hashlib.sha256(f"{repo}\0{fp}\0{first}".encode()).hexdigest()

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
