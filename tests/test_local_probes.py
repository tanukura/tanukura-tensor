"""Local host guard + probe parsers (pure functions; no hardware)."""

from tanukura_tensor import probes, localhost
from tanukura_tensor.config import LocalCfg


def test_guard_fails_closed_and_hints():
    cfg = LocalCfg()
    assert not localhost.guard(localhost.LocalMemory(), cfg).ok  # unknown commit -> fail
    near_crash = localhost.LocalMemory(free_ram_gb=2, commit_limit_gb=96, commit_free_gb=1, vmmem_gb=21, comfyui_gb=15)
    g = localhost.guard(near_crash, cfg, need_ram_gb=2)
    assert not g.ok and any("WSL" in r for r in g.reasons) and any("ComfyUI" in r for r in g.reasons)
    ok = localhost.guard(localhost.LocalMemory(free_ram_gb=40, commit_limit_gb=80, commit_free_gb=48), cfg)
    assert ok.ok and ok.reasons == []


def test_nvidia_and_proc_parsers():
    g = localhost.parse_nvidia_smi("NVIDIA GeForce RTX 5060 Ti, 3927, 16311, 3\n")
    assert g["gpu_name"].startswith("NVIDIA") and round(g["vram_total_gb"]) == 16
    assert localhost.parse_nvidia_smi("garbage") is None
    p = localhost.parse_proc_json('{"vmmem":22548578304,"comfyui":null,"lmstudio":1073741824}')
    assert round(p["vmmem"]) == 21 and p["comfyui"] == 0.0 and p["lmstudio"] == 1.0


def test_prometheus_both_dialects():
    tf = probes.summarize_engine_metrics(probes.parse_prometheus(
        'tensorfold:requests_running 2\ntensorfold:requests_waiting 1\ntensorfold:kv_cache_usage_ratio{pool="0"} 0.5\n'
        'tensorfold:request_latency_seconds_bucket{le="0.1"} 3\n'))
    assert tf["running"] == 2 and tf["waiting"] == 1 and tf["kv_usage"] == 0.5 and tf["prefix_cache_hit_rate"] is None
    v = probes.summarize_engine_metrics(probes.parse_prometheus(
        'vllm:num_requests_running{model_name="m"} 3\nvllm:num_requests_waiting{model_name="m"} 0\n'
        'vllm:kv_cache_usage_perc 0.1\nvllm:prefix_cache_hits_total 90\nvllm:prefix_cache_queries_total 100\n'))
    assert v["running"] == 3 and abs(v["prefix_cache_hit_rate"] - 0.9) < 1e-9


def test_api_root_and_host():
    assert probes.api_root("http://h:8888/v1") == "http://h:8888"
    assert probes.host_of("http://h:8888/v1") == "h"


def test_read_local_memory_never_raises():
    m = localhost.read_local_memory()
    assert isinstance(m.to_dict(), dict)


def test_run_hidden_sends_lf_only_stdin():
    import sys
    done = probes.run_hidden([sys.executable, "-c", "import sys; d=sys.stdin.buffer.read(); print(b'\\r' in d, len(d))"],
                             input_text="a\nb\n")
    assert done is not None and done.stdout.split() == ["False", "4"]


def test_guard_vram_basis_override():
    """A swap passes the card's total as the basis; a plain load uses what is free right now."""
    cfg = LocalCfg()
    busy = localhost.LocalMemory(free_ram_gb=40, commit_limit_gb=80, commit_free_gb=48, vram_total_gb=16, vram_used_gb=10)
    assert not localhost.guard(busy, cfg, need_vram_gb=11.4).ok            # 5.7 GB free
    assert localhost.guard(busy, cfg, need_vram_gb=11.4, vram_free_gb=16).ok  # 11.4 <= 16 - 1.5 margin
