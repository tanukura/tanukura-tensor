"""Leases keep the services alive for exactly as long as a Code Puppy window is open.

Time is fake here: `Clock` only moves when a test says so, so a two-minute grace period costs
nothing. The bridge test is real (a local MockTransport stands in for LM Studio).
"""

import os
import threading
import time

import httpx
import pytest
from conftest import chat_reply, free_port

from tanukura_tensor import clients, monitor, services
from tanukura_tensor.bridge_openai import make_bridge
from tanukura_tensor.config import Settings


class Clock:
    """A monotonic clock a test can wind forward."""

    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def settings(tmp_path):
    return Settings(base_dir=tmp_path, status={"host": "127.0.0.1", "port": free_port()},
                    bridge={"host": "127.0.0.1", "port": free_port()},
                    services={"idle_shutdown": True, "idle_grace_s": 120, "lease_ttl_s": 30, "drain_s": 5})


@pytest.fixture(autouse=True)
def clean_mode(monkeypatch):
    monkeypatch.delenv(services.MODE_ENV, raising=False)


def test_the_last_client_leaving_starts_the_grace_timer(settings):
    clock = Clock()
    store = clients.LeaseStore(settings, clock=clock, alive=lambda pid: True)
    fired = []
    idle = clients.IdleShutdown(grace_s=120, clock=clock, on_idle=lambda: fired.append(clock.now))
    for i in range(3):
        store.register(f"cp-{i}", pid=1000 + i, started=clock.now)

    assert idle.tick(len(store.active())) is False
    store.unregister("cp-0")
    store.unregister("cp-1")
    assert idle.tick(len(store.active())) is False
    assert idle.deadline is None  # two windows left: nothing is scheduled

    store.unregister("cp-2")
    assert idle.tick(0) is False
    assert idle.deadline == clock.now + 120
    clock.advance(119)
    assert idle.tick(0) is False
    clock.advance(1)
    assert idle.tick(0) is True
    assert fired == [clock.now]
    assert idle.tick(0) is False  # fires once


def test_a_client_coming_back_during_the_grace_period_cancels_it(settings):
    clock = Clock()
    store = clients.LeaseStore(settings, clock=clock, alive=lambda pid: True)
    fired = []
    idle = clients.IdleShutdown(grace_s=120, clock=clock, on_idle=lambda: fired.append(1))

    idle.tick(0)
    clock.advance(60)
    store.register("cp-back", pid=42, started=clock.now)

    assert idle.tick(len(store.active())) is False
    assert idle.deadline is None
    clock.advance(120)
    assert idle.tick(len(store.active())) is False
    assert not fired


def test_a_lease_expires_when_its_pid_dies_or_its_ttl_lapses(settings):
    clock = Clock()
    dead = {7}
    store = clients.LeaseStore(settings, clock=clock, alive=lambda pid: pid not in dead)

    store.register("crashed", pid=7, started=clock.now)
    store.register("quiet", pid=8, started=clock.now)
    assert set(store.active()) == {"quiet"}  # the dead window is gone at once

    clock.advance(31)
    assert store.active() == {}  # and the silent one after its TTL


def test_a_heartbeat_revives_a_lease_that_was_about_to_lapse(settings):
    clock = Clock()
    store = clients.LeaseStore(settings, clock=clock, alive=lambda pid: True)
    store.register("cp-1", pid=11, started=clock.now)

    clock.advance(25)
    store.register("cp-1")  # same call as the first registration: renew

    clock.advance(25)
    assert set(store.active()) == {"cp-1"}


def test_persistent_and_autostart_services_never_idle_shut_down(settings, monkeypatch):
    monkeypatch.setenv(services.MODE_ENV, "persistent")
    assert clients.enabled_for(settings) is False

    monkeypatch.delenv(services.MODE_ENV)
    services._write_run(settings, "serve-status", pid=1, mode="persistent")
    assert clients.enabled_for(settings) is False  # a logon service: run until logoff

    fired = []
    idle = clients.IdleShutdown(grace_s=120, enabled=False, clock=Clock(), on_idle=lambda: fired.append(1))
    assert idle.tick(0) is False
    assert idle.deadline is None and not fired


def test_idle_shutdown_can_be_switched_off_in_config(tmp_path):
    settings = Settings(base_dir=tmp_path, services={"idle_shutdown": False})
    assert clients.enabled_for(settings) is False


def test_the_status_service_hands_out_and_revokes_leases(settings):
    store = clients.LeaseStore(settings)
    srv, _ = monitor.make_status_server(settings, snap=lambda s: {"ts": 1, "targets": {}}, leases=store,
                                        idle=clients.IdleShutdown(grace_s=120, enabled=False))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{settings.status.port}"
    try:
        r = httpx.post(f"{url}/clients", json={"client_id": "cp-1", "pid": os.getpid(), "started": 1.0}, timeout=5)
        assert r.status_code == 200
        assert r.json()["ttl_s"] == 30
        assert r.json()["lease"]["client_id"] == "cp-1"

        assert httpx.get(f"{url}/clients", timeout=5).json()["cp-1"]["pid"] == os.getpid()
        assert httpx.get(f"{url}/status", timeout=5).json()["targets"] == {}

        assert httpx.delete(f"{url}/clients/cp-1", timeout=5).json() == {"removed": True}
        assert httpx.get(f"{url}/clients", timeout=5).json() == {}
        assert httpx.delete(f"{url}/clients/cp-1", timeout=5).json() == {"removed": False}
        assert httpx.post(f"{url}/clients", json={}, timeout=5).status_code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_bridge_drains_an_in_flight_request_before_it_exits(settings):
    answering = threading.Event()

    def local(request: httpx.Request) -> httpx.Response:
        answering.set()
        time.sleep(0.4)  # a reply still being written when the idle timer fires
        return httpx.Response(200, json=chat_reply("drained"))

    srv = make_bridge(settings, cluster_ok=False, local_transport=httpx.MockTransport(local), drain_s=5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{settings.bridge.port}"
    body = {"messages": [{"role": "user", "content": "hi"}]}
    answer = {}

    def call():
        answer["r"] = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=10)

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    try:
        assert answering.wait(5)
        assert srv.drain(5) is True  # waited for the reply instead of cutting it in half
        worker.join(5)
        assert answer["r"].status_code == 200
        assert answer["r"].json()["model"] == "tanukura-tensor"

        refused = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=5)
        assert refused.status_code == 503  # new work is refused while draining
    finally:
        srv.shutdown()
        srv.server_close()
