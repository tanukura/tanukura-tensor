"""Targets: leases, busy detection, preflight (fit, engine, weights, license), force-TP, execute gating."""

import json
import socket
import time

import pytest
from conftest import FakeEngine

from tanukura_tensor import localhost, targets
from tanukura_tensor.targets import Leases, NodeMem, Plan, Step, TargetState

EMPTY = {n: NodeMem(n, 121, 118, "GB10", True) for n in ("node-a", "node-b")}


def idle(name):
    return TargetState(name, False, None, None, None)


def test_lease_is_exclusive_and_expires(tmp_path):
    ls = Leases(tmp_path, ttl_s=60)
    ls.acquire("node-a", "me", "ds")
    with pytest.raises(FileExistsError):
        ls.acquire("node-a", "you", "ds")
    lease = ls.get("node-a")
    assert lease and lease.owner == "me"
    f = tmp_path / "node-a.json"
    d = json.loads(f.read_text()); d["created"] = time.time() - 120; f.write_text(json.dumps(d))
    assert ls.get("node-a") is None  # expired lease is cleared
    ls.acquire("node-a", "you", "ds")


def test_existing_listener_busy_for_load_but_not_for_swap(settings, tmp_path):
    eng = FakeEngine(settings.targets["node-a"].port)
    try:
        st = targets.target_state(settings, "node-a", Leases(tmp_path / "l"))
        assert st.listening and st.models == ["DeepSeek-V4.1-Flash-1017"]
        assert any("listener" in r for r in st.busy_reasons)
        swap = st.busy_reasons_for(swap=True)
        assert not any("listener" in r for r in swap) and any("running" in r for r in swap)  # in-flight work still blocks
        pf = targets.preflight(settings, "node-tp2", "ds", Leases(tmp_path / "l"), node_mem=EMPTY, swap=True)
        assert not pf.ok and pf.busy
    finally:
        eng.close()


def test_shared_api_is_probed_once(settings, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(targets, "probe_api", lambda t: (calls.append(t.api), (False, None, None))[1])
    memo = {}
    for name in ("node-a", "node-tp2"):
        targets.target_state(settings, name, Leases(tmp_path), memo=memo)
    assert len(calls) == 1


def test_raw_socket_listener_is_detected(settings, tmp_path):
    s = socket.socket(); s.bind(("127.0.0.1", settings.targets["node-b"].port)); s.listen()
    try:
        st = targets.target_state(settings, "node-b", Leases(tmp_path))
        assert st.listening and st.models is None
    finally:
        s.close()


def test_preflight_fit_math(settings, tmp_path):
    ls = Leases(tmp_path)
    tp = targets.preflight(settings, "node-tp2", "ds", ls, state=idle("node-tp2"), node_mem=EMPTY)
    assert tp.fits is True and tp.ok and tp.engine == "vllm"  # 98.5 + 8 + 6 = 112.5 <= 118
    one = targets.preflight(settings, "node-a", "ds", ls, state=idle("node-a"), node_mem=EMPTY)
    assert one.fits is False and "does NOT fit" in " ".join(one.checks)
    unknown = targets.preflight(settings, "node-tp2", "ds", ls, state=idle("node-tp2"),
                                node_mem={n: NodeMem(n) for n in ("node-a", "node-b")})
    assert unknown.fits is None and not unknown.ok  # ssh failed -> unknown, fail closed


def test_swap_judges_memory_against_total(settings, tmp_path):
    full = {n: NodeMem(n, 121, 6.5, "GB10", True) for n in ("node-a", "node-b")}  # TensorFold holds the rest
    load = targets.preflight(settings, "node-a", "coder", Leases(tmp_path), state=idle("node-a"), node_mem=full)
    assert load.fits is False
    swap = targets.preflight(settings, "node-a", "coder", Leases(tmp_path), state=idle("node-a"), node_mem=full, swap=True)
    assert swap.fits is True and swap.ok and "once the running engine is stopped" in " ".join(swap.checks)


def test_preflight_local_guard(settings, tmp_path):
    good = localhost.LocalMemory(free_ram_gb=40, commit_limit_gb=80, commit_free_gb=48, vram_total_gb=16, vram_used_gb=3.8)
    pf = targets.preflight(settings, "local-gpu", "qwen", Leases(tmp_path), state=idle("local-gpu"), local_mem=good)
    assert pf.ok and pf.engine == "lmstudio"
    tight = localhost.LocalMemory(free_ram_gb=3, commit_limit_gb=96, commit_free_gb=2, vram_total_gb=16, vram_used_gb=12, comfyui_gb=15)
    pf = targets.preflight(settings, "local-gpu", "qwen", Leases(tmp_path), state=idle("local-gpu"), local_mem=tight)
    assert not pf.ok and any("ComfyUI" in c for c in pf.checks)


def test_engine_weights_and_license_checks(settings, tmp_path):
    ls = Leases(tmp_path)
    tf = targets.preflight(settings, "node-tp2", "exl3", ls, state=idle("node-tp2"), node_mem=EMPTY)
    assert tf.engine == "tensorfold" and tf.ok
    single = targets.preflight(settings, "node-a", "exl3", ls, state=idle("node-a"), node_mem=EMPTY)
    assert not single.ok and any("would use vllm" in c for c in single.checks)
    missing = targets.preflight(settings, "node-b", "coder", ls, state=idle("node-b"), node_mem=EMPTY)
    assert not missing.ok and any("weights not on node-b" in c for c in missing.checks)
    tp_missing = targets.preflight(settings, "node-tp2", "coder", ls, state=idle("node-tp2"), node_mem=EMPTY)
    assert not tp_missing.ok  # TP2 needs the weights on BOTH nodes
    closed = targets.preflight(settings, "node-a", "closed", ls, state=idle("node-a"), node_mem=EMPTY)
    assert not closed.ok and any("license" in c for c in closed.checks)


def test_needs_tp(settings):
    assert targets.needs_tp(settings, "node-a", settings.models["ds"]) == "node-tp2"   # 197 GB
    assert targets.needs_tp(settings, "node-a", settings.models["oss"]) is None        # 61 GB fits one node
    assert targets.needs_tp(settings, "node-tp2", settings.models["ds"]) is None


def _plan(settings, target="node-tp2"):
    return Plan("swap", target, "ds", [Step("a", "echo 1", "one"), Step("b", "echo 2", "two")])


def test_execute_holds_leases_only_while_running(settings, tmp_path):
    ls = Leases(tmp_path)
    seen = []
    targets.execute(settings, _plan(settings), ls, runner=lambda s: (seen.append(sorted(ls.all())), (True, "ok"))[1])
    assert seen == [["node-a", "node-b"]] * 2 and ls.all() == {}
    ls.acquire("node-b", "someone", "x")
    with pytest.raises(FileExistsError):  # an operation onto a leased node is impossible
        targets.execute(settings, _plan(settings), ls, runner=lambda s: (True, ""))
    assert list(ls.all()) == ["node-b"]  # the partial lease on node-a was given back


def test_failed_step_releases_lease(settings, tmp_path):
    ls = Leases(tmp_path)
    with pytest.raises(RuntimeError, match="one"):
        targets.execute(settings, _plan(settings, "node-a"), ls, runner=lambda s: (False, "boom"))
    assert ls.all() == {}


def test_wait_ready_polls_until_listed():
    answers = iter([[], ["other"], ["m"]])
    ok, msg = targets.wait_ready("http://h:1/v1", "m", 60, poll_s=0, sleep=lambda s: None,
                                 models=lambda api, timeout: next(answers), health=lambda url, timeout: {"status": "ok"})
    assert ok and "ready" in msg
    ok, msg = targets.wait_ready("http://h:1/v1", "m", 0, sleep=lambda s: None,
                                 models=lambda api, timeout: [], health=lambda url, timeout: None)
    assert not ok and "timed out" in msg


def test_parse_node_mem():
    nm = targets.parse_node_mem("x", "129922326528 6442450944\nNVIDIA GB10\n")
    assert nm.ssh_ok and round(nm.total_gb) == 121 and round(nm.available_gb) == 6 and nm.gpu == "NVIDIA GB10"
    assert not targets.parse_node_mem("x", None).ssh_ok


def test_tensorfold_does_not_need_the_weights_on_the_worker(settings, tmp_path):
    idle = TargetState("node-tp2", False, [], None, None)
    settings.models["exl3"].nodes = ["node-a"]  # what the disk scan sees: the worker reads them over NFS
    pf = targets.preflight(settings, "node-tp2", "exl3", Leases(tmp_path), state=idle, node_mem=EMPTY, swap=True)
    assert not any(c.startswith("weights not on") for c in pf.checks) and any("over NFS" in c for c in pf.checks)
    settings.models["oss"].nodes = ["node-b"]
    pf = targets.preflight(settings, "node-tp2", "oss", Leases(tmp_path), state=idle, node_mem=EMPTY, swap=True)
    assert any(c.startswith("weights not on node-a") for c in pf.checks)  # vLLM still needs them on every node


def test_swap_judges_local_vram_against_total(settings, tmp_path):
    """A busy card must not block a swap: the running local model is unloaded first."""
    busy = localhost.LocalMemory(free_ram_gb=40, commit_limit_gb=80, commit_free_gb=48,
                                 vram_total_gb=16, vram_used_gb=10.2)
    load = targets.preflight(settings, "local-gpu", "qwen", Leases(tmp_path), state=idle("local-gpu"), local_mem=busy)
    assert load.fits is False                                   # 5.8 GB free, needs 5.7 + 2
    swap = targets.preflight(settings, "local-gpu", "qwen", Leases(tmp_path), state=idle("local-gpu"),
                             local_mem=busy, swap=True)
    assert swap.fits is True and "once the local model is unloaded" in " ".join(swap.checks)
