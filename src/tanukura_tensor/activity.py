"""Last route decision and compile status, shared between processes via one small file.

The OpenAI bridge (and the CLI/MCP compile paths) call `record()`; the status service
reads it into every snapshot, which is how the drawer shows "route: cluster-pack …"
without the bridge and the monitor sharing memory. Atomic replace, last writer wins.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tanukura_tensor.config import Settings


def _file(settings: Settings) -> Path:
    return settings.state_dir / "activity.json"


def read(settings: Settings) -> dict:
    try:
        data = json.loads(_file(settings).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def record(settings: Settings, kind: str, **data) -> None:
    """kind = "route" | "compile" | "perf"; never raises (telemetry must not break a request)."""
    try:
        cur = read(settings)
        cur[kind] = {"ts": time.time(), **data}
        p = _file(settings)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{kind}.tmp")
        tmp.write_text(json.dumps(cur, default=str), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass


def record_perf(
    settings: Settings,
    tier: str,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    elapsed_s: float = 0.0,
    ttft_s: float = 0.0,
) -> dict:
    """Update rolling standard LLM throughput metrics for ``sparks`` (TP) and ``local`` (5060 Ti).

    Tracks industry-standard inference metrics per tier and across the whole Cartridge:
      - ``prefill_tps`` (pp): prompt tokens / prefill time (TTFT)
      - ``decode_tps``  (tg): completion tokens / decode time (after first token)
      - ``e2e_tps``    (e2e): (prompt + completion tokens) / total wall-clock elapsed time
      - ``tpot_ms``         : time per output token (1000 / tg)
      - ``ttft_ms``         : time to first token
    Never raises.
    """
    if tier not in ("sparks", "local") or elapsed_s <= 0.0:
        return {}
    p_tok = max(0, int(prompt_tokens))
    c_tok = max(0, int(completion_tokens))
    total_s = max(0.001, float(elapsed_s))

    # Split wall-clock elapsed time into prefill (`ttft_s`) vs decode (`decode_s`).
    # When exact streaming `ttft_s` is measured (`0 < ttft_s < total_s`), both `pp` and `tg` are exact!
    if 0.0 < ttft_s < total_s:
        prefill_s = float(ttft_s)
        decode_s = max(0.001, total_s - prefill_s)
    elif p_tok > 0 and c_tok > 0:
        # Non-streaming fallback: attribute prefill vs decode cleanly without double-counting wall time.
        # Prefill is typically ~6x-10x faster than decode per token; split proportionally for a realistic estimate.
        prefill_weight = p_tok / 8.0
        decode_weight = float(c_tok)
        denom = max(1e-6, prefill_weight + decode_weight)
        prefill_s = max(0.001, total_s * (prefill_weight / denom))
        decode_s = max(0.001, total_s - prefill_s)
    elif p_tok > 0:
        prefill_s = total_s
        decode_s = 0.0
    else:
        prefill_s = 0.0
        decode_s = total_s

    prefill_tps = round(p_tok / prefill_s, 1) if (p_tok > 0 and prefill_s > 0.0) else 0.0
    decode_tps = round(c_tok / decode_s, 1) if (c_tok > 0 and decode_s > 0.0) else 0.0
    total_tok = p_tok + c_tok
    e2e_tps = round(total_tok / total_s, 1) if total_tok > 0 else 0.0
    ttft_ms = round(prefill_s * 1000.0, 1) if prefill_s > 0.0 else 0.0
    tpot_ms = round((decode_s / c_tok) * 1000.0, 1) if (c_tok > 0 and decode_s > 0.0) else 0.0

    # Keep `live_tps` aligned to decode (tg) for local and e2e for Sparks for backward compatibility.
    live_tps = e2e_tps if tier == "sparks" else (decode_tps or e2e_tps)
    try:
        cur = read(settings)
        perf = cur.get("perf") if isinstance(cur.get("perf"), dict) else {}
        t_stat = perf.get(tier) if isinstance(perf.get(tier), dict) else {}
        turns = int(t_stat.get("turns") or 0) + 1
        sum_prompt = int(t_stat.get("prompt_tokens") or 0) + p_tok
        sum_comp = int(t_stat.get("completion_tokens") or 0) + c_tok
        sum_tok = sum_prompt + sum_comp
        sum_sec = float(t_stat.get("elapsed_s") or 0.0) + total_s
        sum_prefill_s = float(t_stat.get("prefill_s") or 0.0) + prefill_s
        sum_decode_s = float(t_stat.get("decode_s") or 0.0) + decode_s

        avg_prefill_tps = round(sum_prompt / sum_prefill_s, 1) if (sum_prompt > 0 and sum_prefill_s > 0.0) else 0.0
        avg_decode_tps = round(sum_comp / sum_decode_s, 1) if (sum_comp > 0 and sum_decode_s > 0.0) else 0.0
        avg_e2e_tps = round(sum_tok / sum_sec, 1) if (sum_tok > 0 and sum_sec > 0.0) else 0.0
        avg_ttft_ms = round((sum_prefill_s / turns) * 1000.0, 1) if sum_prefill_s > 0.0 else 0.0
        avg_tpot_ms = round((sum_decode_s / sum_comp) * 1000.0, 1) if (sum_comp > 0 and sum_decode_s > 0.0) else 0.0
        avg_tps = avg_e2e_tps if tier == "sparks" else (avg_decode_tps or avg_e2e_tps)

        perf[tier] = {
            "ts": time.time(),
            "turns": turns,
            "tokens": sum_tok,
            "prompt_tokens": sum_prompt,
            "completion_tokens": sum_comp,
            "elapsed_s": round(sum_sec, 3),
            "prefill_s": round(sum_prefill_s, 3),
            "decode_s": round(sum_decode_s, 3),
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "e2e_tps": e2e_tps,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "live_tps": live_tps,
            "avg_tps": avg_tps,
            "avg_prefill_tps": avg_prefill_tps,
            "avg_decode_tps": avg_decode_tps,
            "avg_e2e_tps": avg_e2e_tps,
            "avg_ttft_ms": avg_ttft_ms,
            "avg_tpot_ms": avg_tpot_ms,
        }

        sp = perf.get("sparks") if isinstance(perf.get("sparks"), dict) else {}
        lc = perf.get("local") if isinstance(perf.get("local"), dict) else {}
        all_prompt = int(sp.get("prompt_tokens") or 0) + int(lc.get("prompt_tokens") or 0)
        all_comp = int(sp.get("completion_tokens") or 0) + int(lc.get("completion_tokens") or 0)
        all_tok = all_prompt + all_comp
        all_sec = float(sp.get("elapsed_s") or 0.0) + float(lc.get("elapsed_s") or 0.0)
        all_pre_s = float(sp.get("prefill_s") or 0.0) + float(lc.get("prefill_s") or 0.0)
        all_dec_s = float(sp.get("decode_s") or 0.0) + float(lc.get("decode_s") or 0.0)
        all_e2e = round(all_tok / all_sec, 1) if (all_tok > 0 and all_sec > 0.0) else 0.0
        all_pp = round(all_prompt / all_pre_s, 1) if (all_prompt > 0 and all_pre_s > 0.0) else 0.0
        all_tg = round(all_comp / all_dec_s, 1) if (all_comp > 0 and all_dec_s > 0.0) else 0.0
        all_tpot = round((all_dec_s / all_comp) * 1000.0, 1) if (all_comp > 0 and all_dec_s > 0.0) else 0.0
        sp_tok = int(sp.get("tokens") or 0)
        lc_tok = int(lc.get("tokens") or 0)
        perf["overall"] = {
            "ts": time.time(),
            "turns": int(sp.get("turns") or 0) + int(lc.get("turns") or 0),
            "tokens": all_tok,
            "prompt_tokens": all_prompt,
            "completion_tokens": all_comp,
            "elapsed_s": round(all_sec, 3),
            "prefill_tps": all_pp,
            "decode_tps": all_tg,
            "e2e_tps": all_e2e,
            "tpot_ms": all_tpot,
            "overall_tps": all_e2e,
            "sparks_share_pct": round((sp_tok / all_tok) * 100.0, 1) if all_tok > 0 else 0.0,
            "local_share_pct": round((lc_tok / all_tok) * 100.0, 1) if all_tok > 0 else 0.0,
        }
        cur["perf"] = perf
        p = _file(settings)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".perf.tmp")
        tmp.write_text(json.dumps(cur, default=str), encoding="utf-8")
        tmp.replace(p)
        return perf
    except OSError:
        return {}


def reset_perf(settings: Settings) -> None:
    """Clear per-cartridge rolling tok/s counters (called when booting a new cartridge)."""
    try:
        cur = read(settings)
        if "perf" in cur:
            cur.pop("perf", None)
            p = _file(settings)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".perf.tmp")
            tmp.write_text(json.dumps(cur, default=str), encoding="utf-8")
            tmp.replace(p)
    except OSError:
        pass
