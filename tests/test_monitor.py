"""Monitor: snapshot against fake engines, rates, status dots, TP2 member mirroring, ready events, /status."""

import json
import threading
import time
import urllib.request

from conftest import FakeEngine, free_port

from tanukura_tensor import agent, monitor, localhost

LOCAL_MEM = lambda: localhost.LocalMemory(free_ram_gb=40, commit_limit_gb=80, commit_free_gb=48,  # noqa: E731
                                  vram_total_gb=16, vram_used_gb=3, gpu_name="RTX 5060 Ti", gpu_temp_c=41)


def node(name, containers, temp=54.0, ts=None):
    st = agent.AgentState(name, connected=True)
    st.reading = agent.NodeReading(ts or time.time(), temp, 90.0, 28.0, 121.0, 6.5)
    st.containers = containers
    return st


TF_NODES = lambda: {"node-a": node("node-a", [{"name": "tf-head", "image": "i", "labels": {}}]),  # noqa: E731
                    "node-b": node("node-b", [{"name": "tf-lanes", "image": "i", "labels": {}}], temp=51.0)}


def test_rate_tracker_live_then_counters():
    rt = monitor.RateTracker(4)
    assert rt.update(0, {"decode_tokens_per_second": 0.0, "prefill_tokens_per_second": 0.0},
                     {"generation_tokens_total": 100, "prompt_tokens_total": 1000})[0] == 0.0
    d, p, src = rt.update(2, {"decode_tokens_per_second": 0.0}, {"generation_tokens_total": 260, "prompt_tokens_total": 5000})
    assert (d, p, src) == (80.0, 2000.0, "counters")  # live idle but counters moved: use the delta
    d, p, src = rt.update(4, {"decode_tokens_per_second": 77.5, "prefill_tokens_per_second": 1400.0},
                          {"generation_tokens_total": 300, "prompt_tokens_total": 5000})
    assert (d, p, src) == (77.5, 1400.0, "live")
    assert rt.update(6, None, {"generation_tokens_total": 10, "prompt_tokens_total": 0})[0] == 0.0  # restart: no negatives
    assert list(rt.decode) == [0.0, 80.0, 77.5, 0.0] and list(rt.prefill) == [0.0, 2000.0, 1400.0, 0.0]


def test_status_dot_rules():
    dot = monitor.status_dot
    assert dot(listening=False, health=None, models=None, expected=None, leased=False) == ("red", "down")
    assert dot(listening=False, health=None, models=None, expected=None, leased=True) == ("yellow", "loading")
    assert dot(listening=True, health={"warming": True}, models=["m"], expected="m", leased=False) == ("yellow", "warming")
    assert dot(listening=True, health={"status": "error"}, models=["m"], expected="m", leased=False)[0] == "red"
    assert dot(listening=True, health={"status": "ok"}, models=["x"], expected="m", leased=False) == ("yellow", "loading")
    assert dot(listening=True, health={"status": "ok"}, models=["m"], expected="m", leased=False) == ("green", "ready")


def test_tick_tp2_members_mirror_group_and_report_ready(settings):
    eng = FakeEngine(settings.targets["node-a"].port, model="D")
    try:
        mon = monitor.Monitor(settings, agents={}, read_local=LOCAL_MEM)
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        monitor.leases_for(settings).acquire("node-a", "t", "exl3")  # an operation is running: yellow
        snap = mon.tick(nodes_override=TF_NODES())
        tp = snap["targets"]["node-tp2"]
        assert snap["deployments"]["node-tp2"]["engine"] == "tensorfold" and snap["deployment_source"] == "docker"
        assert (tp["dot"], tp["state"]) == ("yellow", "loading")
        monitor.leases_for(settings).release("node-a")
        snap = mon.tick(nodes_override=TF_NODES())
        tp, a, b = (snap["targets"][k] for k in ("node-tp2", "node-a", "node-b"))
        assert (tp["dot"], tp["state"]) == ("green", "ready") and tp["role"] == "tp2 head"
        assert a["role"] == "node-tp2 rank 0" and b["role"] == "node-tp2 rank 1"
        assert a["dot"] == b["dot"] == "green" and b["node"]["reading"]["temp_c"] == 51.0
        assert snap["targets"]["local-gpu"]["dot"] == "red"  # LM Studio not running
        ev = [e for e in snap["events"] if e["target"] == "node-tp2"]
        assert ev and ev[-1]["to"] == "green" and ev[-1]["message"] == "TP2 ready: D"
        assert "node-tp2" in snap["history"] and "node-a" not in snap["history"]  # one engine, one graph
        assert snap["local"]["gpu_temp_c"] == 41 and snap["router"]["threshold_tokens"] == 24000
        json.dumps(snap, default=str)
    finally:
        eng.close()


def test_tick_unreachable_and_idle_nodes(settings):
    mon = monitor.Monitor(settings, agents={}, read_local=LOCAL_MEM)
    dead = agent.AgentState("node-b", error="ssh failed")
    snap = mon.tick(nodes_override={"node-a": node("node-a", []), "node-b": dead})
    assert snap["deployment_source"] == "file"  # node-b unknown -> fall back to the recorded file
    t = snap["targets"]
    assert (t["node-a"]["dot"], t["node-a"]["state"]) == ("grey", "idle")          # reachable, nothing deployed
    assert (t["node-b"]["dot"], t["node-b"]["state"]) == ("red", "unreachable")    # agent can't reach it
    assert (t["node-tp2"]["dot"], t["node-tp2"]["state"]) == ("grey", "inactive")


def test_snapshot_aggregates_fake_engine(settings):
    eng = FakeEngine(settings.targets["node-a"].port)
    try:
        snap = monitor.snapshot(settings, with_ssh=False)
    finally:
        eng.close()
    a = snap["targets"]["node-a"]
    assert a["listening"] and a["models"] == ["DeepSeek-V4.1-Flash-1017"] and a["dot"] == "green"
    assert a["engine"]["kv_usage"] == 0.25 and abs(a["engine"]["prefix_cache_hit_rate"] - 0.8) < 1e-9
    assert a["health"]["max_batch_size"] == 8 and snap["targets"]["local-gpu"]["listening"] is False
    assert "guard" in snap["local"] and snap["leases"] == {}
    assert "node-a" in monitor.render_text(snap)


def test_status_http_endpoint(settings):
    settings.status.port = free_port()
    srv, cache = monitor.make_status_server(settings, interval=0.05, snap=lambda s: {"ts": 1, "ok": True})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for _ in range(50):
            if cache.data.get("ok"):
                break
            time.sleep(0.02)
        with urllib.request.urlopen(f"http://127.0.0.1:{settings.status.port}/status", timeout=2) as r:
            assert json.loads(r.read()) == {"ts": 1, "ok": True}
    finally:
        cache.stop.set(); srv.shutdown(); srv.server_close()
