"""The GB10 node map-reduce context compiler.

Pipeline (see DESIGN.md):
  collect_files -> import_clusters -> make_chunks          (deterministic, local)
  shared_prefix(repo map)                                  (byte-stable -> prefix cache)
  compile_all: N chunk requests, Semaphore(concurrency), gather(return_exceptions)
  reduce_packs: merge/dedupe under a global token budget   (no LLM)
  inject_slices: exact source lines read from disk          (the executor edits real code)
  render_executor_context: JSON-in-tag, escaped             (safe to embed)
"""

from __future__ import annotations

import ast
import asyncio
import html
import json
import math
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field, ValidationError, model_validator

from tanukura_tensor.config import CompilerCfg
from tanukura_tensor.index_cache import IndexCache, git_blob_hash
from tanukura_tensor.llm import ChatClient

# --- token estimate --------------------------------------------------------------

TokenCounter = Callable[[str], int]


def estimate_tokens(text: str) -> int:
    """~3.5 chars/token for code. Swap in the Qwen tokenizer via `TokenCounter` for evals."""
    return math.ceil(len(text) / 3.5)


# --- schema --------------------------------------------------------------------

MAX_ITEMS, MAX_RISKS, MAX_SUMMARY = 32, 16, 2400


class PackItem(BaseModel):
    path: str = Field(max_length=300, description="Repo-relative file path, exactly as shown in the chunk header")
    start_line: int = Field(ge=1, description="First relevant line (1-based, from the numbered chunk)")
    end_line: int = Field(ge=1, description="Last relevant line, inclusive")
    symbol: str = Field("", max_length=200, description="Class/function/type at this range, if any")
    why: str = Field("", max_length=300, description="Why the task needs this range, in one line")
    relevance: int = Field(3, ge=1, le=5, description="5 = must edit, 1 = background")

    @model_validator(mode="after")
    def _order(self) -> "PackItem":
        if self.end_line < self.start_line:
            self.start_line, self.end_line = self.end_line, self.start_line
        return self


class ContextPack(BaseModel):
    items: list[PackItem] = Field(default_factory=list, max_length=MAX_ITEMS,
                                  description="Exact file ranges the task needs; never full files")
    risks: list[str] = Field(default_factory=list, max_length=MAX_RISKS,
                             description="Edge cases, breaking changes, cross-file dependencies (one line each)")
    summary: str = Field("", max_length=MAX_SUMMARY, description="Dense technical summary, at most ~600 tokens")


def response_format() -> dict:
    """Portable structured output (replaces deprecated vLLM guided_json)."""
    return {"type": "json_schema", "json_schema": {"name": "ContextPack", "schema": ContextPack.model_json_schema(), "strict": True}}


def schema_prompt() -> str:
    """The same schema as prompt text, for engines that reject `response_format`.

    TensorFold answers 400 to `response_format` and to the `guided_*` fields ("not supported
    by this engine yet"), so the contract has to move into the system prompt. It is still the
    one source of truth (`ContextPack.model_json_schema()`), and living in the prefix keeps it
    cached across chunks.
    """
    return ("Return ONLY one JSON object matching this JSON Schema. No prose, no markdown fences.\n"
            + json.dumps(ContextPack.model_json_schema(), separators=(",", ":"), sort_keys=True))


# --- repo files & chunking ---------------------------------------------------------

TEXT_EXT = {".py", ".pyi", ".md", ".toml", ".cfg", ".ini", ".json", ".yaml", ".yml", ".txt", ".ts", ".tsx",
            ".js", ".jsx", ".rs", ".go", ".c", ".h", ".cpp", ".hpp", ".cs", ".ps1", ".sh", ".tcss", ".css", ".html"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".pytest_tmp", ".ruff_cache",
             ".mypy_cache", "dist", "build", ".pydantic-ai-harness", ".tox", "state"}
MAX_FILE_BYTES = 256 * 1024


def collect_files(root: Path) -> dict[str, bytes]:
    """Read-only walk; keys are POSIX repo-relative paths, sorted for stability."""
    out: dict[str, bytes] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]) or not p.is_file():
            continue
        if p.suffix.lower() not in TEXT_EXT or p.stat().st_size > MAX_FILE_BYTES:
            continue
        out[rel.as_posix()] = p.read_bytes()
    return dict(sorted(out.items()))


def _module_name(path: str) -> str | None:
    pp = PurePosixPath(path)
    if pp.suffix != ".py":
        return None
    parts = list(pp.with_suffix("").parts)
    if parts and parts[0] in {"src", "lib"}:
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or None


def _imports(path: str, data: bytes) -> set[str]:
    try:
        tree = ast.parse(data.decode("utf-8", "replace"))
    except SyntaxError:
        return set()
    mods: set[str] = set()
    pkg = (_module_name(path) or "").rsplit(".", 1)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = pkg.split(".")[: max(0, len(pkg.split(".")) - node.level + 1)]
                base = ".".join([*up, base]).strip(".")
            mods.add(base)
            mods.update(f"{base}.{a.name}" for a in node.names)
    return mods


def import_clusters(files: dict[str, bytes]) -> list[list[str]]:
    """Connected components of the local import graph; non-Python files cluster by folder."""
    parent = {p: p for p in files}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_mod = {m: p for p in files if (m := _module_name(p))}
    folder_head: dict[str, str] = {}
    for p, data in files.items():
        if p.endswith(".py"):
            for mod in _imports(p, data):
                if mod in by_mod:
                    union(p, by_mod[mod])
        else:
            head = folder_head.setdefault(str(PurePosixPath(p).parent), p)
            union(p, head)
    groups: dict[str, list[str]] = {}
    for p in files:
        groups.setdefault(find(p), []).append(p)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def _numbered(path: str, lines: list[str], start: int) -> str:
    body = "\n".join(f"{i:5d}| {line}" for i, line in enumerate(lines, start))
    return f"### FILE {path} (lines {start}-{start + len(lines) - 1})\n{body}\n"


@dataclass
class Chunk:
    id: int
    paths: list[str]
    text: str


def make_chunks(files: dict[str, bytes], budget_tokens: int, count: TokenCounter = estimate_tokens) -> list[Chunk]:
    """Pack whole clusters per chunk; split a cluster (or a huge file) only when it must."""
    chunks: list[Chunk] = []
    buf, paths = "", []

    def flush() -> None:
        nonlocal buf, paths
        if buf:
            chunks.append(Chunk(len(chunks), paths, buf))
        buf, paths = "", []

    for cluster in import_clusters(files):
        pieces: list[tuple[str, str]] = []
        for p in cluster:
            lines = files[p].decode("utf-8", "replace").splitlines()
            window = max(50, int(budget_tokens * 3.5 / 90))  # ~90 chars per numbered line
            whole = _numbered(p, lines, 1) if lines else f"### FILE {p} (empty)\n"
            if count(whole) <= budget_tokens:
                pieces.append((p, whole))
            else:
                for s in range(0, len(lines), window):
                    pieces.append((p, _numbered(p, lines[s:s + window], s + 1)))
        if count(buf + "".join(t for _, t in pieces)) > budget_tokens:
            flush()
        for p, text in pieces:
            if buf and count(buf + text) > budget_tokens:
                flush()
            buf += text
            if p not in paths:
                paths.append(p)
    flush()
    return chunks


# --- shared prefix (byte-stable) ------------------------------------------------------

SYSTEM_PROMPT = """You are a context compiler for a small local coding model.
Read the repository map and ONE chunk of numbered source. For the TASK, return a
ContextPack JSON object: the exact file ranges (path + start_line/end_line from
the numbered lines) the coder must read or edit, cross-file risks, and a dense
summary. Never write code. Never return whole files when a range will do.
Return only JSON matching the schema."""


def _find_tanukura_map_binary() -> Path | None:
    """Locate the native Rust `tanukura-map` binary if compiled in the workspace or on PATH."""
    env_bin = os.environ.get("TANUKURA_MAP_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    exe = "tanukura-map.exe" if os.name == "nt" else "tanukura-map"
    # .../TANUKURA/tanukura-tensor/src/tanukura_tensor/compiler.py -> .../TANUKURA
    ws_root = Path(__file__).resolve().parents[3]
    for prof in ("release", "debug"):
        cand = ws_root / "tanukura-tools" / "tanukura-map" / "target" / prof / exe
        if cand.is_file():
            return cand
    found = shutil.which("tanukura-map")
    return Path(found) if found else None


def rust_symbol_hints(root: Path) -> dict[str, str]:
    """Build byte-stable per-file Python AST symbol hints using native Rust `tanukura-map`.

    Returns `{posix_rel_path: concise_hint}` containing only deterministic sorted symbol names,
    importer counts, and 1-line module docstrings (no timestamps or timings) so `shared_prefix()`
    preserves exact byte stability for GB10 KV prefix caching. Returns `{}` if unavailable.
    """
    bin_path = _find_tanukura_map_binary()
    if bin_path is None or not root.is_dir():
        return {}
    try:
        proc = subprocess.run(
            [str(bin_path), "overview", str(root), "--max-modules", "5000", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return {}
        data = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}

    hints: dict[str, str] = {}
    for mod in data.get("modules") or []:
        rel = str(mod.get("path") or "").replace("\\", "/")
        if not rel:
            continue
        parts: list[str] = []
        classes = sorted((str(c) for c in (mod.get("classes") or [])), key=lambda s: (s.startswith("_"), s))[:6]
        funcs = sorted((str(f) for f in (mod.get("functions") or [])), key=lambda s: (s.startswith("_"), s))[:8]
        exports = sorted((str(e) for e in (mod.get("exports") or [])), key=lambda s: (s.startswith("_"), s))[:6]
        if classes:
            parts.append("classes:" + ",".join(classes))
        if funcs:
            parts.append("defs:" + ",".join(funcs))
        if not parts and exports:
            parts.append("exports:" + ",".join(exports))
        imp_cnt = int(mod.get("imported_by_count") or 0)
        if imp_cnt > 0:
            parts.append(f"{imp_cnt}imp")
        doc = str(mod.get("doc") or "").strip()
        if doc:
            parts.append(doc[:80])
        if parts:
            hints[rel] = " | ".join(parts)[:180]
    return hints


def shared_prefix(files: dict[str, bytes], cache: IndexCache | None = None, *,
                  schema_in_prompt: bool = False,
                  symbol_hints: dict[str, str] | None = None) -> str:
    """System prompt + repo map. No timestamps/ids/task text: identical bytes for
    identical repo state, so the GB10 node's prefix cache hits on every chunk.

    `schema_in_prompt` trades `response_format` for schema text in the prefix. Either way the
    prefix depends only on repo state, so the cache still hits."""
    head = SYSTEM_PROMPT + ("\n\n" + schema_prompt() if schema_in_prompt else "")
    rows = []
    for p, data in sorted(files.items()):
        n = data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1)
        summ = cache.peek(git_blob_hash(data)) if cache else None
        hint = (symbol_hints or {}).get(p) if not summ else None
        note = summ or hint
        rows.append(f"{p}  [{n} lines]" + (f"  - {note}" if note else ""))
    return f"{head}\n\nREPOSITORY MAP\n" + "\n".join(rows) + "\n"


def chunk_messages(prefix: str, chunk: Chunk, task: str) -> list[dict]:
    return [{"role": "system", "content": prefix},
            {"role": "user", "content": f"TASK:\n{task}\n\nCHUNK {chunk.id}:\n{chunk.text}"}]


# --- map ---------------------------------------------------------------------

@dataclass
class ChunkResult:
    chunk: Chunk
    pack: ContextPack
    degraded: bool = False
    error: str = ""
    attempts: int = 1


def _parse(text: str) -> ContextPack:
    # `raw_decode` stops at the end of the first complete value. Slicing first-`{` to
    # last-`}` instead would span two objects when the model keeps talking after the pack.
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text, start)
    return ContextPack.model_validate(obj)


def fallback_pack(chunk: Chunk, files: dict[str, bytes]) -> ContextPack:
    """Non-LLM stand-in when a chunk can't be compiled: low-relevance file heads."""
    items = []
    for p in chunk.paths[:MAX_ITEMS]:
        n = max(1, files.get(p, b"").count(b"\n"))
        items.append(PackItem(path=p, start_line=1, end_line=min(n, 60), why="fallback: chunk compile failed", relevance=1))
    return ContextPack(items=items)


async def compile_chunk(client: ChatClient, cfg: CompilerCfg, prefix: str, chunk: Chunk, task: str,
                        files: dict[str, bytes]) -> ChunkResult:
    """One map call. finish_reason=='length' -> retry once with a bigger cap -> fallback."""
    caps = [cfg.max_tokens, cfg.retry_max_tokens]
    err = ""
    for attempt, cap in enumerate(caps, 1):
        try:
            fmt = {"response_format": response_format()} if cfg.structured_output else {}
            # A reasoning model spends `max_tokens` thinking and never emits the pack, so
            # engines like TensorFold need thinking switched off via request_params.
            res = await client.chat(cfg.model, chunk_messages(prefix, chunk, task), temperature=0.0,
                                    max_tokens=cap, **fmt, **cfg.request_params)
        except Exception as exc:  # network/HTTP: fall back, never kill the run
            err = f"{type(exc).__name__}: {exc}"
            break
        if res.finish_reason == "length":
            err = f"truncated at max_tokens={cap}"
            continue
        try:
            return ChunkResult(chunk, _parse(res.content), attempts=attempt)
        except (ValidationError, ValueError) as exc:
            err = f"invalid pack: {str(exc)[:200]}"
    return ChunkResult(chunk, fallback_pack(chunk, files), degraded=True, error=err, attempts=len(caps))


async def compile_all(client: ChatClient, cfg: CompilerCfg, prefix: str, chunks: list[Chunk], task: str,
                      files: dict[str, bytes]) -> list[ChunkResult]:
    sem = asyncio.Semaphore(cfg.concurrency)

    async def one(c: Chunk) -> ChunkResult:
        async with sem:
            return await compile_chunk(client, cfg, prefix, c, task, files)

    raw = await asyncio.gather(*(one(c) for c in chunks), return_exceptions=True)
    out = []
    for c, r in zip(chunks, raw, strict=True):
        out.append(r if isinstance(r, ChunkResult) else
                   ChunkResult(c, fallback_pack(c, files), degraded=True, error=f"{type(r).__name__}: {r}"))
    return out


# --- reduce ----------------------------------------------------------------------

def _merge_ranges(items: list[PackItem], gap: int = 3) -> list[PackItem]:
    items = sorted(items, key=lambda i: (i.start_line, i.end_line))
    merged: list[PackItem] = []
    for it in items:
        if merged and it.start_line <= merged[-1].end_line + gap:
            last = merged[-1]
            better = it if it.relevance > last.relevance else last
            merged[-1] = PackItem(path=last.path, start_line=last.start_line, end_line=max(last.end_line, it.end_line),
                                  symbol=last.symbol or it.symbol, why=better.why or last.why or it.why,
                                  relevance=max(last.relevance, it.relevance))
        else:
            merged.append(it)
    return merged


def pack_tokens(pack: ContextPack, count: TokenCounter = estimate_tokens) -> int:
    return count(pack.model_dump_json())


def reduce_packs(packs: list[ContextPack], budget_tokens: int, count: TokenCounter = estimate_tokens) -> ContextPack:
    """Merge per-path ranges, dedupe risks, then trim lowest value until under budget."""
    by_path: dict[str, list[PackItem]] = {}
    mentions: dict[str, int] = {}
    for pk in packs:
        for it in pk.items:
            by_path.setdefault(it.path, []).append(it)
        for p in {it.path for it in pk.items}:
            mentions[p] = mentions.get(p, 0) + 1
    items = [m for p in sorted(by_path) for m in _merge_ranges(by_path[p])]
    items.sort(key=lambda i: (-i.relevance, -mentions[i.path], i.path, i.start_line))
    seen, risks = set(), []
    for pk in packs:
        for r in pk.risks:
            key = " ".join(r.lower().split())
            if key and key not in seen:
                seen.add(key)
                risks.append(r)
    summaries = [pk.summary.strip() for pk in sorted(packs, key=lambda p: -max((i.relevance for i in p.items), default=0)) if pk.summary.strip()]
    summary = ""
    for s in dict.fromkeys(summaries):
        if len(summary) + len(s) + 1 > MAX_SUMMARY:
            break
        summary = f"{summary}\n{s}".strip()
    pack = ContextPack(items=items[:MAX_ITEMS], risks=risks[:MAX_RISKS], summary=summary)
    while pack_tokens(pack, count) > budget_tokens:
        if len(pack.items) > 1 and pack.items[-1].relevance <= 2:
            pack.items.pop()
        elif len(pack.risks) > 2:
            pack.risks.pop()
        elif len(pack.summary) > 200:
            pack.summary = pack.summary[: int(len(pack.summary) * 0.8)]
        elif pack.items:
            pack.items.pop()
        elif pack.risks:
            pack.risks.pop()
        else:
            pack.summary = pack.summary[: len(pack.summary) // 2]
            if not pack.summary:
                break
    return pack


# --- inject exact slices -------------------------------------------------------------

@dataclass
class Slice:
    path: str
    start: int
    end: int
    text: str


def inject_slices(root: Path, pack: ContextPack, budget_tokens: int, *, pad: int = 2,
                  count: TokenCounter = estimate_tokens) -> list[Slice]:
    """Read the exact lines from disk (not from the model). Paths outside root are refused."""
    root = root.resolve()
    out: list[Slice] = []
    used = 0
    for it in pack.items:
        p = (root / it.path).resolve()
        if root not in p.parents or not p.is_file():
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        s, e = max(1, it.start_line - pad), min(len(lines), it.end_line + pad)
        if s > e:
            continue
        text = "\n".join(f"{i:5d}| {lines[i - 1]}" for i in range(s, e + 1))
        cost = count(text)
        if used + cost > budget_tokens:
            room_lines = int((budget_tokens - used) * 3.5 / 90)
            if room_lines < 5:
                break
            e = min(e, s + room_lines)
            text = "\n".join(f"{i:5d}| {lines[i - 1]}" for i in range(s, e + 1))
            cost = count(text)
        out.append(Slice(it.path, s, e, text))
        used += cost
    return out


# --- render ----------------------------------------------------------------------

def json_for_tag(obj: object) -> str:
    """JSON that cannot close or open a tag: <, >, & are \\u-escaped (still valid JSON)."""
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def render_executor_context(pack: ContextPack, slices: list[Slice]) -> str:
    parts = [f"<context_pack>{json_for_tag(pack.model_dump())}</context_pack>"]
    for s in slices:
        body = s.text.replace("</source", "<\\/source")
        parts.append(f'<source path="{html.escape(s.path, quote=True)}" lines="{s.start}-{s.end}">\n{body}\n</source>')
    return "\n".join(parts)


# --- orchestration ------------------------------------------------------------------

@dataclass
class CompileReport:
    pack: ContextPack
    slices: list[Slice]
    context: str
    chunks: int
    degraded: int
    errors: list[str] = field(default_factory=list)
    prefix_tokens: int = 0


@dataclass
class RepoPlan:
    files: dict[str, bytes]
    prefix: str
    chunks: list[Chunk]


def prepare(root: Path, cfg: CompilerCfg, cache: IndexCache | None = None,
            count: TokenCounter = estimate_tokens, *, use_rust_map: bool | None = None) -> RepoPlan:
    """The deterministic local half of the pipeline: files -> prefix -> chunks.

    Shared by `compile_repo` and the CLI dry-run so the two cannot disagree about which
    prefix the chunks were built for (schema-in-prompt or `response_format`).
    """
    files = collect_files(root)
    want_rust = cfg.rust_repo_map if use_rust_map is None else use_rust_map
    hints = rust_symbol_hints(root) if want_rust else None
    prefix = shared_prefix(files, cache, schema_in_prompt=not cfg.structured_output, symbol_hints=hints)
    return RepoPlan(files, prefix, make_chunks(files, cfg.chunk_token_budget, count))


async def compile_repo(root: Path, task: str, client: ChatClient, cfg: CompilerCfg, *,
                       cache: IndexCache | None = None, count: TokenCounter = estimate_tokens) -> CompileReport:
    plan = prepare(root, cfg, cache, count)
    results = await compile_all(client, cfg, plan.prefix, plan.chunks, task, plan.files)
    pack = reduce_packs([r.pack for r in results], cfg.pack_token_budget, count)
    slices = inject_slices(root, pack, cfg.slice_token_budget, count=count)
    return CompileReport(pack, slices, render_executor_context(pack, slices), len(plan.chunks),
                         sum(r.degraded for r in results), [r.error for r in results if r.error], count(plan.prefix))
