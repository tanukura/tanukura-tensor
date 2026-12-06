"""Eval harness skeleton: same fixed tasks, three modes, scripted pass/fail.

Modes
- direct-local : executor model only, no ContextPack
- pack-local   : compile on the GB10 nodes, executor answers with the pack + slices
- cluster-only  : the GB10 node model answers directly (raw files, capped)
Each task's `check` is scripted: {kind="regex", pattern=...} on the answer, or
{kind="command", argv=[...]} that receives the answer on stdin (exit 0 = pass).
Output: eval/results/run-<ts>.json; `--write-threshold` updates threshold.json
(which the router reads). The CLI refuses to run without --execute.
"""

from __future__ import annotations

import json
import re
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tanukura_tensor import pipeline, probes
from tanukura_tensor.compiler import collect_files, compile_repo, estimate_tokens
from tanukura_tensor.config import Settings
from tanukura_tensor.llm import ChatClient

MODES = ("direct-local", "pack-local", "cluster-only")


@dataclass
class EvalTask:
    id: str
    prompt: str
    repo: str
    check: dict
    tags: list[str] = field(default_factory=list)


def load_tasks(path: Path) -> list[EvalTask]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [EvalTask(**t) for t in data.get("task", [])]


def check(task: EvalTask, answer: str) -> bool:
    kind = task.check.get("kind")
    if kind == "regex":
        return re.search(task.check["pattern"], answer or "", re.S | re.M) is not None
    if kind == "command":
        done = probes.run_hidden(list(task.check["argv"]), timeout=float(task.check.get("timeout", 120)), input_text=answer)
        return bool(done) and done.returncode == 0
    raise ValueError(f"unknown check kind {kind!r}")


@dataclass
class Result:
    task: str
    mode: str
    passed: bool
    seconds: float
    tokens_in: int
    error: str = ""


async def run_one(settings: Settings, task: EvalTask, mode: str, *, node: ChatClient, local: ChatClient) -> Result:
    repo = Path(task.repo) if Path(task.repo).is_absolute() else settings.base_dir / task.repo
    msgs = [{"role": "user", "content": task.prompt}]
    t0 = time.perf_counter()
    try:
        if mode == "direct-local":
            res = await local.chat(settings.local.executor_model, msgs, **pipeline.executor_params(settings))
            tokens = estimate_tokens(task.prompt)
        elif mode == "pack-local":
            rep = await compile_repo(repo, task.prompt, node, settings.compiler)
            res = await local.chat(settings.local.executor_model, pipeline.executor_messages(msgs, rep.context),
                                   **pipeline.executor_params(settings))
            tokens = estimate_tokens(rep.context)
        else:
            raw = "".join(f"### {p}\n{b.decode('utf-8', 'replace')}\n" for p, b in collect_files(repo).items())
            raw = raw[: settings.compiler.chunk_token_budget * 4]
            res = await node.chat(settings.compiler.model, [{"role": "system", "content": raw}, *msgs])
            tokens = estimate_tokens(raw)
        return Result(task.id, mode, check(task, res.content), time.perf_counter() - t0, tokens)
    except Exception as exc:
        return Result(task.id, mode, False, time.perf_counter() - t0, 0, f"{type(exc).__name__}: {exc}")


async def run_all(settings: Settings, tasks: list[EvalTask], modes=MODES, *, node: ChatClient, local: ChatClient) -> list[Result]:
    out = []
    for t in tasks:  # sequential on purpose: timing numbers must not contend
        for m in modes:
            out.append(await run_one(settings, t, m, node=node, local=local))
    return out


def recommend_threshold(results: list[Result], current: int) -> int:
    """Smallest direct-local input size where pack-local wins; else keep current."""
    by = {(r.task, r.mode): r for r in results}
    wins = [by[(t, "direct-local")].tokens_in for (t, m) in by if m == "pack-local"
            and by[(t, m)].passed and (t, "direct-local") in by and not by[(t, "direct-local")].passed]
    return min(wins) if wins else current


def summarize(results: list[Result]) -> dict:
    out = {}
    for m in {r.mode for r in results}:
        rs = [r for r in results if r.mode == m]
        out[m] = {"pass_rate": sum(r.passed for r in rs) / len(rs), "mean_s": sum(r.seconds for r in rs) / len(rs), "n": len(rs)}
    return out


def write_results(settings: Settings, results: list[Result], *, write_threshold: bool) -> Path:
    d = settings.base_dir / "eval" / "results"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"run-{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps({"summary": summarize(results), "results": [asdict(r) for r in results]}, indent=2), encoding="utf-8")
    if write_threshold:
        th = recommend_threshold(results, settings.router.threshold_tokens)
        (settings.path(settings.router.threshold_file)).write_text(json.dumps({"threshold_tokens": th, "from": f.name}), encoding="utf-8")
    return f
