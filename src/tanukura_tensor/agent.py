"""Per-node telemetry agent: ONE persistent ssh session per node, read line by line.

The status service starts one `NodeAgent` per GB10 node. Each opens a single
`ssh … bash -s` whose script loops forever on the node, printing one compact line
every `interval_s` seconds, so a 3 s poll never forks a new ssh (or a new TCP
handshake) per tick. If the session drops, the agent reconnects with backoff.

Wire format (one line each, space separated; parse_line() is the only reader):
    I <hostname>|<board>|<gpu name>, <compute cap>   (once, when the session starts)
    T <epoch> <temp_c>,<util_pct>,<power_w> <mem_total_b>,<mem_avail_b>
    D <name>|<image>|<labels>        (every `docker_every` ticks, then)
    E                                (end of the container list)

The remote loop is read-only (nvidia-smi, free, docker ps) and dies with the
session: once ssh closes, the next echo hits a closed pipe and bash exits.
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field

from tanukura_tensor import discovery
from tanukura_tensor.probes import HIDDEN

GB = 1024**3


def agent_script(interval_s: float, docker_every: int) -> str:
    """The node-side loop; LF-only and sent over stdin, so nothing is installed on the node."""
    return (
        # Who this node is (see discovery): hostname, board (DMI, else device tree), GPU model.
        "b=$(cat /sys/class/dmi/id/product_name 2>/dev/null || tr -d '\\0' < /proc/device-tree/model 2>/dev/null)\n"
        "q=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -1)\n"
        'echo "I $(hostname)|${b}|${q}" || exit 0\n'
        "i=0\n"
        "while :; do\n"
        "  g=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw"
        " --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')\n"
        "  m=$(free -b | awk '/^Mem:/{print $2\",\"$7}')\n"
        '  echo "T $(date +%s) ${g:-,,} ${m:-,}" || exit 0\n'
        f"  if [ $((i % {int(docker_every)})) -eq 0 ]; then\n"
        "    docker ps --format 'D {{.Names}}|{{.Image}}|{{.Labels}}' 2>/dev/null\n"
        "    echo E || exit 0\n"
        "  fi\n"
        f"  i=$((i+1)); sleep {interval_s:g}\n"
        "done\n"
    )


def _num(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # "[N/A]" from nvidia-smi on unified-memory boards, or empty
        return None


@dataclass
class NodeReading:
    ts: float
    temp_c: float | None = None
    gpu_util: float | None = None
    power_w: float | None = None
    mem_total_gb: float | None = None
    mem_avail_gb: float | None = None


def parse_tick(line: str) -> NodeReading | None:
    """`T <epoch> t,u,p total,avail` -> NodeReading; None for anything malformed."""
    parts = line.split()
    if len(parts) < 4 or parts[0] != "T":
        return None
    ts = _num(parts[1])
    if ts is None:
        return None
    gpu = (parts[2].split(",") + ["", "", ""])[:3]
    mem = (parts[3].split(",") + ["", ""])[:2]
    total, avail = _num(mem[0]), _num(mem[1])
    return NodeReading(ts, _num(gpu[0]), _num(gpu[1]), _num(gpu[2]),
                       total / GB if total else None, avail / GB if avail else None)


def parse_container(line: str) -> dict | None:
    """`D name|image|k=v,k=v` -> {name, image, labels}."""
    if not line.startswith("D "):
        return None
    name, _, rest = line[2:].partition("|")
    image, _, labels = rest.partition("|")
    lab = dict(kv.split("=", 1) for kv in labels.split(",") if "=" in kv)
    return {"name": name.strip(), "image": image.strip(), "labels": lab}


@dataclass
class AgentState:
    name: str
    connected: bool = False
    reading: NodeReading | None = None
    containers: list[dict] | None = None
    """None until the first docker listing arrives (unknown is not the same as empty)."""
    error: str = ""
    reconnects: int = 0
    identity: discovery.Identity | None = None
    _pending: list[dict] = field(default_factory=list, repr=False)

    def feed(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if line.startswith("I "):
            self.identity = discovery.parse_identity(line) or self.identity
        elif line.startswith("T "):
            r = parse_tick(line)
            if r:
                self.reading = r
        elif line.startswith("D "):
            c = parse_container(line)
            if c:
                self._pending.append(c)
        elif line == "E":
            self.containers, self._pending = self._pending, []

    def public(self, now: float, stale_after: float) -> dict:
        d = {"name": self.name, "connected": self.connected, "error": self.error, "reconnects": self.reconnects,
             "containers": self.containers, "identity": self.identity.public() if self.identity else None}
        r = self.reading
        d["reading"] = asdict(r) if r else None
        d["stale"] = r is None or now - r.ts > stale_after
        return d


class NodeAgent:
    """Owns the ssh process for one node and a reader thread; `state` is always safe to read."""

    def __init__(self, name: str, ssh_target: str, *, interval_s: float = 3.0, docker_every: int = 5,
                 popen=subprocess.Popen, sleep=time.sleep):
        self.name, self.ssh_target = name, ssh_target
        self.interval_s, self.docker_every = interval_s, docker_every
        self.state = AgentState(name)
        self._popen, self._sleep = popen, sleep
        self._proc = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def argv(self) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=2", self.ssh_target, "bash", "-s"]

    def start(self) -> NodeAgent:
        if self.ssh_target and self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"agent-{self.name}", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass

    def run_once(self) -> None:
        """One ssh session, read to EOF. Split out so tests can drive it with a fake Popen."""
        script = agent_script(self.interval_s, self.docker_every).encode()
        proc = self._popen(self.argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           creationflags=HIDDEN)
        self._proc = proc
        try:
            proc.stdin.write(script)
            proc.stdin.close()
            self.state.connected, self.state.error = True, ""
            for raw in proc.stdout:
                if self._stop.is_set():
                    break
                self.state.feed(raw.decode("utf-8", "replace"))
        finally:
            self.state.connected = False
            try:
                proc.kill()
            except OSError:
                pass
            self._proc = None

    def _run(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.run_once()
                self.state.error = self.state.error or "session ended"
            except OSError as exc:
                self.state.error = f"{type(exc).__name__}: {exc}"
            if self._stop.is_set():
                break
            self.state.reconnects += 1
            backoff = 2.0 if time.monotonic() - started > 60 else min(60.0, backoff * 2)
            self._sleep(backoff)
