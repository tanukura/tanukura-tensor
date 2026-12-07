"""One aggregated status snapshot, and the long-running monitor behind GET /status.

`Monitor.tick()` builds the snapshot the Bento drawer and the Command Center read:
- per target: listening / served models / engine metrics / health, a status dot
  (red = down or failed, yellow = loading/warming/operation running, green = ready:
  health ok AND /v1/models lists the deployed model, grey = idle/inactive), its role
  ("tp2 rank 1"), and decode/prefill tok/s.
- per GB10 node node: GPU temp/util/power and memory from the persistent ssh agent.
- history: the last N decode/prefill samples per serving target (the graphs).
- events: dot transitions ("node-tp2 ready"), so the drawer can report back.
- deployments (from docker, via the agent), activity (route/compile), leases,
  the local host memory + guard, router threshold, catalog summary.

Throughput: TensorFold's /health `live` rates are used when non-zero, otherwise
counter deltas over the tick (generation_tokens_total + generation_tokens_running,
prompt_tokens_total), which is also what works for vLLM. Read-only throughout.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from tanukura_tensor import activity, agent, backends, catalog, clients, discovery, localhost, probes, services, targets
from tanukura_tensor.config import Settings
from tanukura_tensor.router import effective_threshold


def log(message: str) -> None:
    """A service's log file is its stderr, so one line here is one line there."""
    print(message, file=sys.stderr, flush=True)


def leases_for(settings: Settings) -> targets.Leases:
    return targets.Leases(settings.path(settings.leases.dir), settings.leases.ttl_s)


# --- pure pieces (unit-tested) ----------------------------------------------

class RateTracker:
    """decode/prefill tok/s for one engine, plus a bounded history for the graphs."""

    def __init__(self, n: int = 60):
        self.decode: deque[float] = deque(maxlen=n)
        self.prefill: deque[float] = deque(maxlen=n)
        self._last: tuple[float, float, float] | None = None

    def update(self, ts: float, live: dict | None, engine: dict | None) -> tuple[float | None, float | None, str]:
        gen = prompt = None
        if engine and engine.get("generation_tokens_total") is not None:
            gen = engine["generation_tokens_total"] + (engine.get("generation_tokens_running") or 0)
            prompt = engine.get("prompt_tokens_total") or 0.0
        d_delta = p_delta = None
        if gen is not None and self._last and ts > self._last[0]:
            dt = ts - self._last[0]
            d_delta = max(0.0, (gen - self._last[1]) / dt)       # negative = engine restarted
            p_delta = max(0.0, (prompt - self._last[2]) / dt)
        if gen is not None:
            self._last = (ts, gen, prompt)
        live = live or {}
        d_live, p_live = live.get("decode_tokens_per_second"), live.get("prefill_tokens_per_second")
        d, src = (float(d_live), "live") if d_live else (d_delta, "counters")
        p = float(p_live) if p_live else p_delta
        if d is None and d_live is not None:  # first tick: live 0.0 is still a reading
            d, p, src = float(d_live), float(p_live or 0.0), "live"
        if d is not None:
            self.decode.append(round(d, 2))
            self.prefill.append(round(p or 0.0, 2))
        return d, p, src


def status_dot(*, listening: bool, health: dict | None, models: list[str] | None, expected: str | None,
               leased: bool) -> tuple[str, str]:
    """(dot, label): red down/failed, yellow loading/warming, green ready."""
    if leased:
        return "yellow", "loading"
    if not listening:
        return "red", "down"
    if isinstance(health, dict):
        if health.get("warming"):
            return "yellow", "warming"
        if health.get("status") not in (None, "ok"):
            return "red", f"health {health.get('status')}"
    if expected and expected not in (models or []):
        return "yellow", "loading"
    if not models:
        return "yellow", "no models"
    return "green", "ready"


def one_shot_nodes(settings: Settings) -> dict[str, agent.AgentState]:
    """CLI path: one ssh per node running a single agent iteration (same parser)."""
    out = {}
    script = agent.agent_script(1, 1).replace("while :; do", "for _ in 1; do")
    for name, t in settings.targets.items():
        if t.kind != "node":
            continue
        st = agent.AgentState(name)
        text = probes.ssh(t.ssh, script, timeout=15)
        if text is None:
            st.error = "ssh failed"
        else:
            st.connected = True
            for line in text.splitlines():
                st.feed(line)
        out[name] = st
    return out


# --- the monitor ---------------------------------------------------------------

class Monitor:
    def __init__(self, settings: Settings, *, agents: dict[str, agent.NodeAgent] | None = None,
                 clock=time.time, probe=targets.probe_api, read_local=None):
        self.s = settings
        tel = settings.telemetry
        if agents is None:
            agents = {n: agent.NodeAgent(n, t.ssh, interval_s=tel.interval_s, docker_every=tel.docker_every)
                      for n, t in settings.targets.items() if t.kind == "node" and t.ssh}
        self.agents = agents
        self.clock, self.probe = clock, probe
        self.read_local = read_local or (lambda: localhost.read_local_memory(procs_max_age_s=tel.local_procs_every_s))
        self.rates: dict[str, RateTracker] = {}
        self.dots: dict[str, str] = {}
        self.events: deque[dict] = deque(maxlen=30)
        self._last_deps: dict | None = None

    def start(self) -> Monitor:
        for a in self.agents.values():
            a.start()
        return self

    def stop(self) -> None:
        for a in self.agents.values():
            a.stop()

    close = stop

    def _nodes(self, override: dict[str, agent.AgentState] | None) -> dict[str, dict]:
        now = self.clock()
        stale = 3 * self.s.telemetry.interval_s + 5
        states = override if override is not None else {n: a.state for n, a in self.agents.items()}
        return {n: st.public(now, stale) for n, st in states.items()}

    def _deployments(self, nodes: dict[str, dict]) -> tuple[dict, str]:
        containers = {n: d["containers"] for n, d in nodes.items()}
        found = backends.discover(self.s, containers) if containers else None
        if found is not None:
            if found != self._last_deps:
                backends.save_deployments(self.s, found)
                self._last_deps = found
            return found, "docker"
        return backends.load_deployments(self.s), "file"

    def _event(self, target: str, shown: str, old: str | None, new: str, label: str, model: str | None) -> None:
        if old is not None and old != new:
            self.events.append({"ts": self.clock(), "target": target, "from": old, "to": new, "label": label,
                                "model": model, "message": f"{shown} {label}" + (f": {model}" if model else "")})

    def tick(self, *, nodes_override: dict[str, agent.AgentState] | None = None) -> dict:
        s, now = self.s, self.clock()
        leases = leases_for(s)
        lease_map = leases.all()
        nodes = self._nodes(nodes_override)
        deps, dep_source = self._deployments(nodes)
        member_of = {n: (k, i) for k, d in deps.items() for i, n in enumerate(d.get("nodes", [])) if n != k}
        served_apis = {s.targets[k].api for k in deps if k in s.targets}
        memo: dict = {}
        out: dict = {"ts": now, "targets": {}, "leases": lease_map, "nodes": nodes,
                     "deployments": deps, "deployment_source": dep_source}
        mem = self.read_local()
        idents = {n: discovery.from_dict(d.get("identity")) for n, d in nodes.items()}
        local_ident = discovery.Identity(mem.hostname or "", "", mem.gpu_name or "", mem.compute_cap or "")
        idents |= {n: local_ident for n, t in s.targets.items() if t.kind == "lmstudio"}
        shown = discovery.labels(s, idents)
        for name, t in s.targets.items():
            if t.api not in memo:  # node-a and node-tp2 share one API: probe it once per tick
                listening, models, metrics = self.probe(t)
                health = probes.get_json(probes.api_root(t.api) + "/health") if listening and t.kind != "lmstudio" else None
                memo[t.api] = (listening, models, metrics, health if isinstance(health, dict) else None)
            listening, models, metrics, health = memo[t.api]
            engine = probes.summarize_engine_metrics(metrics) if metrics else None
            dep = deps.get(name)
            leased = any(m in lease_map for m in targets.members(s, name) + [name])
            entry = {"kind": t.kind, "api": t.api, "listening": listening, "models": models, "engine": engine,
                     "health": {k: health.get(k) for k in ("status", "warming", "live", "max_batch_size")} if health else None,
                     "deployment": dep, "role": "", "decode": None, "prefill": None, **shown.get(name, {})}
            st = targets.TargetState(name, listening, models, engine, None)
            entry["busy"] = st.busy_reasons_for(swap=True)
            if name in member_of and not dep:
                grp, rank = member_of[name]
                entry["role"] = f"{grp} rank {rank}"
                entry["dot"], entry["state"] = "pending", ""  # filled from the group below
            elif dep or t.kind == "lmstudio" or (not deps and listening):
                expected = dep.get("served_name") if dep else None
                entry["dot"], entry["state"] = status_dot(listening=listening, health=health, models=models,
                                                          expected=expected, leased=leased)
                if t.kind == "node-tp" or (dep and len(dep.get("nodes", [])) > 1):
                    entry["role"] = f"tp{len(dep['nodes']) if dep else len(t.members)} head"
                if listening and t.kind != "lmstudio":
                    rt = self.rates.setdefault(name, RateTracker(s.telemetry.history))
                    entry["decode"], entry["prefill"], entry["rate_source"] = rt.update(
                        now, (health or {}).get("live"), engine)
            elif t.api in served_apis or t.kind == "node-tp":
                entry["dot"], entry["state"] = ("yellow", "loading") if leased else ("grey", "inactive")
            else:
                node = nodes.get(name)
                reachable = node and node.get("connected") and not node.get("stale")
                entry["dot"], entry["state"] = ("yellow", "loading") if leased else (
                    ("grey", "idle") if reachable or node is None else ("red", "unreachable"))
            if t.kind == "node":
                entry["node"] = nodes.get(name)
            out["targets"][name] = entry
        for name, entry in out["targets"].items():  # members mirror their group's dot and rates
            if entry["dot"] == "pending":
                grp = out["targets"].get(member_of[name][0], {})
                entry["dot"], entry["state"] = grp.get("dot", "grey"), grp.get("state", "")
                entry["decode"], entry["prefill"] = grp.get("decode"), grp.get("prefill")
                node = entry.get("node") or {}
                if node and not node.get("connected") and node.get("stale"):
                    entry["dot"], entry["state"] = "red", "node unreachable"
            dep = entry.get("deployment") or {}
            self._event(name, entry.get("label", name), self.dots.get(name), entry["dot"], entry["state"],
                        dep.get("served_name") or (entry.get("models") or [None])[0])
            self.dots[name] = entry["dot"]
        out["local"] = mem.to_dict() | {"device": local_ident.device} | {"guard": asdict(localhost.guard(mem, s.local))}
        out["history"] = {k: {"decode": list(r.decode), "prefill": list(r.prefill)} for k, r in self.rates.items()}
        out["events"] = list(self.events)
        out["activity"] = activity.read(s)
        th, src = effective_threshold(s.router, s.base_dir)
        out["router"] = {"threshold_tokens": th, "source": src}
        cat = catalog.load(s)
        out["catalog"] = {"ts": cat.get("ts"), "entries": len(cat.get("entries", [])),
                          "errors": cat.get("errors", {})} if cat else None
        return out


def snapshot(settings: Settings, *, with_ssh: bool = True) -> dict:
    """One-shot snapshot for the CLI / MCP (no background agents)."""
    mon = Monitor(settings, agents={})
    return mon.tick(nodes_override=one_shot_nodes(settings) if with_ssh else {})


def render_text(snap: dict) -> str:
    """Compact plain-text view for `tanukura-tensor status` (the drawer is the rich view)."""
    lines = []
    for name, e in snap.get("targets", {}).items():
        r = ((e.get("node") or {}).get("reading") or {})
        temp = f"{r['temp_c']:.0f}C" if r.get("temp_c") is not None else "-"
        dec = f"{e['decode']:.1f}" if e.get("decode") is not None else "-"
        pre = f"{e['prefill']:.0f}" if e.get("prefill") is not None else "-"
        model = (e.get("deployment") or {}).get("served_name") or ",".join(e.get("models") or []) or "-"
        lines.append(f"{e.get('dot', '?'):6} {name:10} {e.get('state', ''):12} {e.get('role', ''):14} "
                     f"{model[:28]:28} dec {dec:>7} pre {pre:>7} temp {temp}")
    sp = snap.get("local", {})
    lines.append(f"{sp.get('hostname') or 'local'} {sp.get('gpu_name')} {sp.get('gpu_temp_c')}C vram {sp.get('vram_used_gb') or 0:.1f}/"
                 f"{sp.get('vram_total_gb') or 0:.1f} GB commit free {sp.get('commit_free_gb') or 0:.1f} GB "
                 f"guard {'ok' if sp.get('guard', {}).get('ok') else 'BLOCK'}")
    rt = snap.get("router", {})
    lines.append(f"router threshold {rt.get('threshold_tokens')} ({rt.get('source')}); leases {list(snap.get('leases', {}))}")
    return "\n".join(lines)


# --- HTTP ------------------------------------------------------------------------

class _Cache:
    """Snapshot refreshed by one background thread, so /status is instant."""

    def __init__(self, settings: Settings, interval: float, snap):
        self.settings, self.interval, self.snap = settings, interval, snap
        self.data: dict = {"ts": 0, "loading": True}
        self.stop = threading.Event()

    def loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.data = self.snap(self.settings)
            except Exception as exc:  # monitor must never die
                self.data = {"ts": time.time(), "error": f"{type(exc).__name__}: {exc}"}
            self.stop.wait(self.interval)


def make_status_server(settings: Settings, *, interval: float | None = None, snap=None,
                       monitor: Monitor | None = None, leases: clients.LeaseStore | None = None,
                       idle: clients.IdleShutdown | None = None) -> tuple[ThreadingHTTPServer, _Cache]:
    """Default: a started Monitor (persistent agents) ticking every telemetry.interval_s.

    `GET /status` is the snapshot; `POST /clients` and `DELETE /clients/<id>` are the Code
    Puppy leases that keep the services alive (`clients.py`). When the last lease goes, the
    idle watcher bows out: bridge stopped, agents closed, run files gone, exit 0.
    """
    if snap is None:
        mon = (monitor or Monitor(settings)).start()
        snap = lambda _s: mon.tick()  # noqa: E731
    else:
        mon = monitor
    cache = _Cache(settings, interval or settings.telemetry.interval_s, snap)
    store = leases or clients.LeaseStore(settings)

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: object) -> None:
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}"
            try:
                return json.loads(raw)
            except ValueError:
                return {}

        def do_GET(self):  # noqa: N802
            path = self.path.rstrip("/")
            if path in ("/status", ""):
                self._send(200, cache.data)
            elif path == "/clients":
                self._send(200, store.snapshot())
            else:
                self.send_error(404)

        def do_POST(self):  # noqa: N802
            path = self.path.rstrip("/")
            if path == "/shutdown":
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    self.send_error(403)
                    return
                self._send(200, {"stopping": True})

                def _stop() -> None:
                    cache.stop.set()
                    if mon is not None:
                        try:
                            mon.stop()
                        except Exception:  # noqa: BLE001
                            pass
                    services.clear_run(settings, "serve-status")
                    srv.shutdown()

                threading.Thread(target=_stop, name="tanukura-status-shutdown", daemon=True).start()
                return
            if path != "/clients":
                self.send_error(404)
                return
            body = self._body()
            client_id = str(body.get("client_id") or "").strip()
            if not client_id:
                self._send(400, {"error": "client_id is required"})
                return
            try:
                pid = int(body["pid"]) if body.get("pid") is not None else None
            except (TypeError, ValueError):
                pid = None
            lease = store.register(client_id, pid=pid, started=float(body.get("started") or 0.0))
            self._send(200, {"lease": lease.public(), "ttl_s": store.ttl_s})

        def do_DELETE(self):  # noqa: N802
            path = self.path.rstrip("/")
            if not path.startswith("/clients/"):
                self.send_error(404)
                return
            self._send(200, {"removed": store.unregister(unquote(path.rsplit("/", 1)[-1]))})

        def log_message(self, *a):  # quiet
            pass

    srv = ThreadingHTTPServer((settings.status.host, settings.status.port), H)
    if idle is None:
        idle = clients.IdleShutdown(grace_s=settings.services.idle_grace_s,
                                    enabled=clients.enabled_for(settings),
                                    on_idle=lambda: _bow_out(settings, srv, mon, cache))
    srv.leases, srv.idle = store, idle  # what the tests (and `/status` readers) reach for
    threading.Thread(target=cache.loop, daemon=True).start()
    if idle.enabled:
        threading.Thread(target=_idle_loop, args=(idle, store, settings), daemon=True).start()
    return srv, cache


def _idle_loop(idle: clients.IdleShutdown, store: clients.LeaseStore, settings: Settings) -> None:
    """Wait briefly for startup or first client lease, then tick once a second until idle fires.

    Never deadlocks when `serve-bridge` is stopped (e.g. direct-Sparks cartridges that only use
    `serve-status`), so `serve-status` + its SSH agents always bow out cleanly after the last
    Code Puppy window exits.
    """
    startup_deadline = time.monotonic() + 15.0
    while time.monotonic() < startup_deadline:
        if store.active() or services.all_healthy(settings):
            break
        time.sleep(0.5)
    while not idle.fired:
        time.sleep(1.0)
        idle.tick(len(store.active()))


def _bow_out(
    settings: Settings,
    srv: ThreadingHTTPServer,
    mon: Monitor | None,
    cache: _Cache | None = None,
) -> None:
    """The last window left: stop the bridge politely, close the agents, forget the run files.

    Only these two local processes: models on the GB10 nodes and in LM Studio keep running.
    """
    log(f"[tensor] idle shutdown: no clients for {settings.services.idle_grace_s:g} s")
    if cache is not None:
        cache.stop.set()
    services.stop_one(settings, "serve-bridge")
    if mon is not None:
        mon.stop()
    for svc in services.SERVICES:
        services.clear_run(settings, svc)
    threading.Thread(target=srv.shutdown, daemon=True).start()
