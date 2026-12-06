"""Targets, leases, preflight, plans and the (gated) executor.

Targets (from tensor.toml): node-a, node-b (single node), node-tp2 (both,
TP=2), local-gpu (LM Studio on the 5060 Ti). Load/swap *plans* are built in
`backends`; this module owns what every plan shares.

Safety model
- A *lease* file per physical target (state/leases/<name>.json) is taken with
  O_CREAT|O_EXCL for the length of one operation, so two operations can never race
  onto one box. node-tp2 leases both members. A held lease is what the monitor
  shows as the yellow "loading" dot; it is released when the plan ends.
- A target is *busy* when it holds a foreign lease OR its engine reports
  running/waiting requests (in-flight work is never killed). An existing listener
  only counts as busy for a plain load; a swap expects one and stops it.
- Plans only build Steps. Nothing runs unless `execute(...)` is called, and the
  CLI only calls it with --execute (and, for a plan that stops a running engine,
  --confirm-stop naming exactly what it stops).
"""

from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tanukura_tensor import probes, localhost
from tanukura_tensor.config import ModelCfg, Settings, TargetCfg

OS_MARGIN_GB = 6.0  # per-GB10 node headroom kept for the OS / page cache


# --- leases ------------------------------------------------------------------

@dataclass
class Lease:
    target: str
    owner: str
    model: str
    pid: int
    created: float
    ttl_s: int

    def expired(self, now: float | None = None) -> bool:
        return (now or time.time()) > self.created + self.ttl_s


class Leases:
    def __init__(self, directory: Path, ttl_s: int = 7200):
        self.dir = directory
        self.ttl_s = ttl_s

    def _file(self, target: str) -> Path:
        return self.dir / f"{target}.json"

    def get(self, target: str) -> Lease | None:
        try:
            lease = Lease(**json.loads(self._file(target).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None
        if lease.expired():
            self._file(target).unlink(missing_ok=True)
            return None
        return lease

    def acquire(self, target: str, owner: str, model: str) -> Lease:
        """Atomically take a lease; raises FileExistsError when it is held."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.get(target)  # clears an expired one
        lease = Lease(target, owner, model, os.getpid(), time.time(), self.ttl_s)
        fd = os.open(self._file(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(asdict(lease), f)
        return lease

    def release(self, target: str) -> None:
        self._file(target).unlink(missing_ok=True)

    def all(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if self.dir.is_dir():
            for f in sorted(self.dir.glob("*.json")):
                lease = self.get(f.stem)
                if lease:
                    out[f.stem] = asdict(lease)
        return out


# --- target state ------------------------------------------------------------

@dataclass
class NodeMem:
    name: str
    total_gb: float | None = None
    available_gb: float | None = None
    gpu: str | None = None
    ssh_ok: bool = False


_NODE_MEM = "free -b | awk '/^Mem:/{print $2, $7}'\nnvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1\n"


def parse_node_mem(name: str, text: str | None) -> NodeMem:
    node = NodeMem(name)
    if not text:
        return node
    lines = text.strip().splitlines()
    try:
        total, avail = (float(x) for x in lines[0].split()[:2])
        node.total_gb, node.available_gb, node.ssh_ok = total / localhost.GB, avail / localhost.GB, True
    except (ValueError, IndexError):
        return node
    node.gpu = lines[1].strip() if len(lines) > 1 else None
    return node


def read_node_mem(name: str, tcfg: TargetCfg) -> NodeMem:
    """One-shot ssh (CLI/preflight only; the status service uses the persistent agent)."""
    return parse_node_mem(name, probes.ssh(tcfg.ssh, _NODE_MEM))


@dataclass
class TargetState:
    name: str
    listening: bool
    models: list[str] | None
    engine: dict | None
    lease: dict | None
    members: list[str] = field(default_factory=list)
    metrics: dict | None = None

    def busy_reasons_for(self, *, swap: bool) -> list[str]:
        r = []
        if self.lease:
            r.append(f"leased by {self.lease['owner']} for {self.lease['model']}")
        if self.listening and not swap:
            r.append(f"port already has a listener (serving {self.models or 'unknown'}); use swap")
        if self.engine and ((self.engine.get("running") or 0) + (self.engine.get("waiting") or 0)) > 0:
            r.append(f"engine has {self.engine.get('running')} running / {self.engine.get('waiting')} waiting requests")
        return r

    @property
    def busy_reasons(self) -> list[str]:
        return self.busy_reasons_for(swap=False)


def members(settings: Settings, name: str) -> list[str]:
    t = settings.targets[name]
    return list(t.members) if t.kind == "node-tp" else [name]


def probe_api(t: TargetCfg) -> tuple[bool, list[str] | None, dict | None]:
    """(listening, served models, raw Prometheus sums) for one API; read-only GETs."""
    listening = probes.port_listening(probes.host_of(t.api), t.port)
    models = probes.served_models(t.api) if listening else None
    metrics = None
    if listening and t.kind != "lmstudio":
        text = probes.get_text(probes.api_root(t.api) + "/metrics")
        metrics = probes.parse_prometheus(text) if text else None
    return listening, models, metrics


def target_state(settings: Settings, name: str, leases: Leases, *, memo: dict | None = None) -> TargetState:
    """`memo` shares one probe between targets on the same API (node-a and node-tp2 today)."""
    t = settings.targets[name]
    memo = memo if memo is not None else {}
    if t.api not in memo:
        memo[t.api] = probe_api(t)
    listening, models, metrics = memo[t.api]
    engine = probes.summarize_engine_metrics(metrics) if metrics else None
    lease = None
    for m in members(settings, name) + ([name] if t.kind == "node-tp" else []):
        lease = lease or (asdict(x) if (x := leases.get(m)) else None)
    return TargetState(name, listening, models, engine, lease, members(settings, name), metrics)


# --- preflight -----------------------------------------------------------------

def engine_for(settings: Settings, target: str, model_key: str) -> str:
    """Which engine would serve `model_key` on `target`."""
    t = settings.targets[target]
    if t.kind == "lmstudio":
        return "lmstudio"
    for eng in settings.engines.values():
        if eng.kind == "tensorfold" and eng.group == target and eng.model == model_key:
            return "tensorfold"
    return "vllm"


def per_node_need(m: ModelCfg, n_nodes: int) -> float:
    return m.size_gb / n_nodes + m.kv_overhead_gb + OS_MARGIN_GB


@dataclass
class Preflight:
    target: str
    model: str
    ok: bool
    fits: bool | None          # None = unknown (ssh failed)
    busy: list[str]
    checks: list[str]
    nodes: list[dict] = field(default_factory=list)
    engine: str = ""


def preflight(settings: Settings, target: str, model_key: str, leases: Leases, *,
              state: TargetState | None = None, node_mem: dict[str, NodeMem] | None = None,
              local_mem: localhost.LocalMemory | None = None, models: dict[str, ModelCfg] | None = None,
              swap: bool = False) -> Preflight:
    """Fit + busy + engine + weights-present checks. Injected state/mem keep this testable offline.

    For a swap, memory is judged against the node's total (what is running now gets stopped
    first); for a plain load, against what is free right now.
    """
    models = models or settings.models
    t, m = settings.targets[target], models[model_key]
    state = state or target_state(settings, target, leases)
    checks: list[str] = []
    fits: bool | None
    nodes: list[dict] = []
    engine = engine_for(settings, target, model_key)
    loadable = engine in m.runtimes
    if not loadable:
        checks.append(f"model runs on {m.runtimes}, but {target} would use {engine}")
    if t.kind == "lmstudio":
        mem = local_mem or localhost.read_local_memory()
        need_v = m.size_gb + m.kv_overhead_gb
        # A swap unloads the local model first, so judge against the card's total — the same
        # way the node branch does. Judging against what is free now makes any swap onto a
        # busy card look impossible, including reloading the model that is already there.
        basis = mem.vram_total_gb if swap else None
        g = localhost.guard(mem, settings.local, need_ram_gb=1.0, need_vram_gb=need_v, vram_free_gb=basis)
        fits = g.ok
        checks += [f"needs ~{need_v:.1f} GB VRAM (weights {m.size_gb} + KV {m.kv_overhead_gb})"] + g.reasons
        if swap and mem.vram_total_gb is not None:
            now = f"{mem.vram_free_gb:.1f} GB free now" if mem.vram_free_gb is not None else "free VRAM unknown"
            checks.append(f"fits once the local model is unloaded "
                          f"({need_v:.1f} <= {mem.vram_total_gb:.1f} GB total; {now})")
        nodes.append(mem.to_dict())
    else:
        names = members(settings, target)
        missing = [n for n in names if m.nodes and n not in m.nodes]
        if missing and engine == "tensorfold":
            # The launcher places the weights itself: the worker reads the head's checkpoint
            # over NFS into its own rank cache, so a disk scan never finds them on the worker.
            checks.append(f"weights on {', '.join(m.nodes)}; start.sh serves them to {', '.join(missing)} over NFS")
        elif missing:
            loadable = False
            checks.append(f"weights not on {', '.join(missing)} (on: {', '.join(m.nodes) or 'unknown'})")
        need = per_node_need(m, len(names))
        checks.append(f"needs ~{need:.1f} GB per node ({m.size_gb} GB / {len(names)} + KV {m.kv_overhead_gb} + OS {OS_MARGIN_GB})")
        fits, unknown = True, False
        for n in names:
            nm = (node_mem or {}).get(n) or read_node_mem(n, settings.targets[n])
            nodes.append(asdict(nm))
            total = nm.total_gb or settings.targets[n].mem_total_gb or None
            if total is None:
                unknown = True
                checks.append(f"{n}: memory unknown (ssh failed)")
                continue
            if need > total:
                fits = False
                checks.append(f"{n}: does NOT fit even empty ({need:.1f} > {total:.1f} GB total)")
            elif not nm.ssh_ok:
                unknown = True
                checks.append(f"{n}: fits on paper vs {total:.1f} GB total; live free memory unknown (ssh failed)")
            elif swap or state.listening:
                checks.append(f"{n}: fits once the running engine is stopped ({need:.1f} <= {total:.1f} GB); "
                              f"now {nm.available_gb:.1f} GB available")
            elif nm.available_gb is not None and need > nm.available_gb:
                fits = False
                checks.append(f"{n}: {need:.1f} GB > {nm.available_gb:.1f} GB available now")
            else:
                checks.append(f"{n}: ok ({need:.1f} <= {nm.available_gb:.1f} GB available)")
        if fits and unknown:
            fits = None
    if m.license not in ("MIT", "Apache-2.0"):
        loadable = False
        checks.append(f"license {m.license!r} is not MIT/Apache-2.0")
    busy = state.busy_reasons_for(swap=swap)
    return Preflight(target, model_key, ok=bool(fits) and loadable and not busy, fits=fits, busy=busy,
                     checks=checks, nodes=nodes, engine=engine)


def needs_tp(settings: Settings, target: str, m: ModelCfg, node_total_gb: float | None = None) -> str | None:
    """The node-tp target to use instead of single-node `target`, when one node can't hold `m`."""
    t = settings.targets[target]
    if t.kind != "node":
        return None
    total = node_total_gb or t.mem_total_gb
    if not total or per_node_need(m, 1) <= total:
        return None
    for name, cand in settings.targets.items():
        if cand.kind == "node-tp" and target in cand.members:
            return name
    return None


# --- plans ---------------------------------------------------------------------

@dataclass
class Step:
    where: str            # "local", "wait", or an ssh destination
    command: str          # exact shell text (bash on GB10 nodes, argv-joined locally, a description for wait)
    note: str
    argv: list[str] | None = None   # local steps run this argv directly (no shell)
    wait: dict | None = None        # where == "wait": {"api", "model", "timeout_s"}
    timeout_s: float = 180          # local/ssh steps; TensorFold's start.sh needs minutes


@dataclass
class Plan:
    action: str
    target: str
    model: str
    steps: list[Step]
    docs: list[str] = field(default_factory=list)
    stops: list[str] = field(default_factory=list)
    """Running deployments this plan stops (e.g. "node-tp2"); non-empty means --confirm-stop."""
    rollback: list[Step] = field(default_factory=list)
    leases: list[str] = field(default_factory=list)
    """Targets leased while the plan runs (every node it touches, including the ones it stops)."""

    def render(self) -> str:
        lines = [f"# {self.action} {self.model} on {self.target} (dry-run: nothing executed)"]
        lines += [f"# {d}" for d in self.docs]
        if self.stops:
            lines.append(f"# STOPS running: {', '.join(self.stops)}")
        for i, s in enumerate(self.steps, 1):
            lines.append(f"# step {i}: {s.note}")
            lines.append(f"[{s.where}] {s.command}")
        if self.rollback:
            lines.append("# rollback (run if the new engine never becomes ready):")
            lines += [f"[{s.where}] {s.command}" for s in self.rollback]
        return "\n".join(lines)


def wait_ready(api: str, model: str, timeout_s: float, *, poll_s: float = 5.0, sleep=time.sleep,
               models=probes.served_models, health=probes.get_json) -> tuple[bool, str]:
    """Poll until /v1/models lists `model` and /health (when present) is not warming."""
    deadline = time.monotonic() + timeout_s
    while True:
        served = models(api, timeout=3.0) or []
        if model in served:
            h = health(probes.api_root(api) + "/health", timeout=3.0)
            if not isinstance(h, dict) or (h.get("status", "ok") == "ok" and not h.get("warming")):
                return True, f"{model} ready on {api}"
        if time.monotonic() >= deadline:
            return False, f"timed out after {timeout_s:.0f}s waiting for {model} on {api} (serving {served})"
        sleep(poll_s)


def _run_step(step: Step) -> tuple[bool, str]:
    if step.where == "wait":
        w = step.wait or {}
        return wait_ready(w["api"], w["model"], float(w.get("timeout_s", 1800)))
    if step.where == "local":
        done = probes.run_hidden(step.argv or shlex.split(step.command), timeout=max(300, step.timeout_s))
    else:
        done = probes.run_hidden(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", step.where, "bash", "-s"],
                                 timeout=step.timeout_s, input_text=step.command + "\n")
    if done is None:
        return False, "could not start"
    return done.returncode == 0, (done.stdout + done.stderr).strip()


def execute(settings: Settings, plan: Plan, leases: Leases, *, owner: str = "tanukura-tensor", runner=None,
            on_event=None) -> list[str]:
    """Run a plan for real. Leases make concurrent operations impossible.

    `runner(step) -> (ok, output)` is injectable (tests use a fake; the default runs ssh/local
    hidden and polls readiness). On failure the lease is released and the error names the step;
    the rollback steps are *printed* by the CLI, never run automatically.
    """
    runner = runner or _run_step
    names = plan.leases or members(settings, plan.target)
    out: list[str] = []
    taken: list[str] = []
    try:
        for n in names:
            leases.acquire(n, owner, plan.model)
            taken.append(n)
    except FileExistsError:
        for n in taken:
            leases.release(n)
        raise
    try:
        for step in plan.steps:
            ok, text = runner(step)
            out.append(text)
            if on_event:
                on_event({"step": step.note, "ok": ok})
            if not ok:
                raise RuntimeError(f"step failed: {step.note}: {text}")
    except BaseException:
        for n in names:
            leases.release(n)
        raise
    for n in names:  # done: what is deployed now is recorded by backends.record(), not by a lease
        leases.release(n)
    return out
