"""Decide: direct-local (the executor on the local host) or cluster-pack (compile on GB10 nodes, then local).

Signals
- size: estimated prompt tokens (task + attached context + candidate repo files)
- cross-file: >= N distinct files involved, or cross-cutting wording in the task
Defaults are conservative because measured TP=2 prefill on V4-Flash 0731 was
~23 s TTFT at 32k and ~79 s at 128k (MiaAI-Lab numbers); 1017 is unbenchmarked.
The eval harness writes eval/results/threshold.json, which overrides the toml.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from tanukura_tensor.config import RouterCfg

CROSS_CUTTING = re.compile(
    r"\b(refactor|rename|across|every (caller|call site|module|file)|all (callers|usages|files)|"
    r"migrate|cross[- ]file|whole (repo|codebase|project)|architecture|dependency graph|"
    r"(review|audit|analyze|inspect|explain|understand|overview|summarize|trace|debug)\b.*\b(repo|codebase|project|module|code|files|app|service|stack|pipeline)|"
    r"(this|the) (repo|codebase|project)|where is\b|how does\b.*\bwork)\b",
    re.IGNORECASE,
)


DEEP_ANALYTICS = re.compile(
    r"\b(architect|architecture|blueprint|design|scaffold|build\b.*\b(project|app|system|cli|service|pipeline|harness|agent|tool|stack)|"
    r"create\b.*\b(project|folder|app|system|service|harness|agent)|plan\b.*\b(project|build|impl|implementation|architecture)|"
    r"deep\s+analy|root\s+cause|trade[- ]?offs?|benchmark|optimi[sz]e|summari[sz]e|diagnos[ei]|post[- ]?mortem)\b",
    re.IGNORECASE,
)


@dataclass
class Route:
    route: str            # "direct-local" | "cluster-pack" | "sparks-analyze" | "sparks-summarize"
    reason: str
    tokens: int
    files: int
    threshold: int


def effective_threshold(cfg: RouterCfg, base_dir: Path) -> tuple[int, str]:
    f = Path(cfg.threshold_file)
    f = f if f.is_absolute() else base_dir / f
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return int(data["threshold_tokens"]), f"eval ({f.name})"
    except (OSError, ValueError, KeyError, TypeError):
        return cfg.threshold_tokens, "config default"


def decide(task: str, conv_tokens: int, files: int, cfg: RouterCfg, base_dir: Path, *,
           repo_tokens: int = 0, cluster_ok: bool = True, has_repo: bool = True,
           message_count: int = 1) -> Route:
    """conv_tokens: what the executor would read anyway; repo_tokens: what a
    cross-cutting task would otherwise need to read from the repo."""
    threshold, source = effective_threshold(cfg, base_dir)
    cross = files >= cfg.cross_file_min_files or bool(CROSS_CUTTING.search(task))
    analytic = bool(DEEP_ANALYTICS.search(task))
    need = conv_tokens + (repo_tokens if cross else 0)
    if not cluster_ok:
        return Route("direct-local", "nodes unavailable/busy" if has_repo else "no repo to compile", need, files, threshold)
    # Long multi-turn conversation with no repo (or very small repo): Sparks summarize & compress older history.
    if conv_tokens >= threshold and not has_repo and message_count >= 6:
        return Route("sparks-summarize", f"summarize {conv_tokens} tok >= {threshold} ({source})", need, files, threshold)
    if has_repo and conv_tokens >= threshold:
        return Route("cluster-pack", f"{conv_tokens} tokens >= {threshold} ({source})", need, files, threshold)
    if has_repo and cross and need >= cfg.cross_file_min_tokens:
        return Route("cluster-pack", f"cross-file signal and {need} >= {cfg.cross_file_min_tokens}", need, files, threshold)
    if analytic:
        return Route("sparks-analyze", "deep analytics / design brief on sparks", need, files, threshold)
    if not has_repo:
        return Route("direct-local", "no repo to compile", need, files, threshold)
    return Route("direct-local", f"{need} tokens below thresholds ({source})" + (" (cross-file but small)" if cross else ""),
                 need, files, threshold)
