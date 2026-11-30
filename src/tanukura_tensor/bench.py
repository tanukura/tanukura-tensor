"""Small prefill/decode benchmark against the GB10 node engine, and the router threshold from it.

Each probe streams one chat completion and times it:
  prefill tok/s = prompt_tokens / time-to-first-token
  decode  tok/s = (completion_tokens - 1) / (last token - first token)
A random nonce opens every prompt so the prefix cache can't flatter prefill. Prompts are
real source text from a repo (so tokenization looks like the compiler's traffic).
Sizes run one at a time (no contention); then one round at `concurrency` (<= 4) shows
aggregate decode under the fan-out the compiler uses.

Threshold rule (documented in threshold.json):
  threshold = clamp(floor_1000(prefill_tok_s@~32k * handoff_budget_s), min_tokens, local_cap)
i.e. hand a conversation to the GB10 nodes once they can digest it within `handoff_budget_s`,
but never later than the local executor's comfortable window (`local_cap`).
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from pathlib import Path

import httpx

from tanukura_tensor.compiler import collect_files
from tanukura_tensor.config import Settings

SIZES = (2000, 8000, 32000, 64000)


def filler(repo: Path, tokens: int) -> str:
    """~`tokens` tokens of real source (4 chars/token estimate), cycling files."""
    blobs = [b.decode("utf-8", "replace") for b in collect_files(repo).values()] or ["x = 1\n"]
    out, n, i = [], 0, 0
    while n < tokens * 4:
        b = blobs[i % len(blobs)]
        out.append(b)
        n += len(b)
        i += 1
    return "".join(out)[: tokens * 4]


async def probe(client: httpx.AsyncClient, url: str, model: str, prompt: str, *, max_tokens: int,
                params: dict) -> dict:
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0.0,
            "stream_options": {"include_usage": True}, **params,
            "messages": [{"role": "user", "content": f"[{secrets.token_hex(8)}]\n{prompt}\n\nSummarize the code above in detail."}]}
    t0 = time.perf_counter()
    first = last = None
    usage: dict = {}
    async with client.stream("POST", url, json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    pt, ct = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    ttft = (first - t0) if first else None
    span = (last - first) if first and last and last > first else None
    return {"prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct, "ttft_s": ttft,
            "prefill_tok_s": (pt - cached) / ttft if ttft else None,
            "decode_tok_s": (ct - 1) / span if span and ct > 1 else None, "total_s": time.perf_counter() - t0}


async def run(settings: Settings, api: str, repo: Path, *, sizes=SIZES, concurrency: int = 4,
              max_tokens: int = 256, transport: httpx.AsyncBaseTransport | None = None) -> dict:
    concurrency = max(1, min(4, concurrency))  # fan-out is capped at 4 on purpose
    url = api.rstrip("/") + "/chat/completions"
    model, params = settings.compiler.model, dict(settings.index.request_params)
    async with httpx.AsyncClient(timeout=900, transport=transport) as cl:
        single = []
        for n in sizes:
            single.append({"target_tokens": n, **await probe(cl, url, model, filler(repo, n), max_tokens=max_tokens, params=params)})
        t0 = time.perf_counter()
        par = await asyncio.gather(*(probe(cl, url, model, filler(repo, 2000), max_tokens=max_tokens, params=params)
                                     for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    agg = sum(p["completion_tokens"] for p in par) / wall if wall else None
    return {"model": model, "single": single, "parallel": {"n": concurrency, "aggregate_decode_tok_s": agg, "runs": par}}


def recommend(res: dict, *, handoff_budget_s: float = 10.0, min_tokens: int = 8000, local_cap: int = 24000) -> dict:
    rows = [r for r in res["single"] if r.get("prefill_tok_s")]
    ref = min(rows, key=lambda r: abs(r["prompt_tokens"] - 32000)) if rows else None
    rate = ref["prefill_tok_s"] if ref else None
    th = local_cap if rate is None else int(max(min_tokens, min(local_cap, rate * handoff_budget_s)) // 1000 * 1000)
    return {"threshold_tokens": th, "rule": f"clamp(prefill@~32k x {handoff_budget_s:g}s, {min_tokens}, {local_cap})",
            "prefill_tok_s_ref": rate, "ref_prompt_tokens": ref["prompt_tokens"] if ref else None}


def write(settings: Settings, res: dict, rec: dict) -> Path:
    d = settings.base_dir / "eval" / "results"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps({"bench": res, "recommendation": rec}, indent=2), encoding="utf-8")
    settings.path(settings.router.threshold_file).write_text(json.dumps({**rec, "from": f.name}, indent=2), encoding="utf-8")
    return f
