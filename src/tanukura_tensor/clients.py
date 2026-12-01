"""Client leases and idle shutdown: the services live only while a Code Puppy window does.

Code Puppy (through `tanukura_tui`) registers with `POST /clients` when its drawer opens,
renews every 10 s, and says goodbye with `DELETE /clients/<id>` on exit. A lease also expires
when its TTL lapses or its PID is gone, so a crashed or killed window cannot hold the
services open forever.

When the last lease goes, `IdleShutdown` waits `idle_grace_s` for another window. If none
arrives, the status service stops the bridge (graceful, `drain_s` for in-flight requests),
closes its ssh agents, removes the run files and exits 0. Services started `persistent`
(`services start --persistent`, or a logon service from `install.py --autostart`) never
idle-shut down: they run until `services stop` or logoff.

Nothing here touches a GB10 node or LM Studio: only the two local processes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from tanukura_tensor import services
from tanukura_tensor.config import Settings


@dataclass
class Lease:
    """One Code Puppy window's claim on the services."""

    client_id: str
    pid: int | None = None
    started: float = 0.0
    renewed: float = field(default_factory=time.time)

    def public(self) -> dict:
        return {"client_id": self.client_id, "pid": self.pid, "started": self.started, "renewed": self.renewed}


class LeaseStore:
    """In-memory leases for this status service, pruned by TTL and by PID liveness.

    The store lives exactly as long as the status service: if it dies the services are gone
    anyway, and every window re-registers on its next heartbeat.
    """

    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time.time,
                 alive: Callable[[int], bool] = services.alive):
        self.settings, self._clock, self._alive = settings, clock, alive
        self.leases: dict[str, Lease] = {}

    @property
    def ttl_s(self) -> float:
        return self.settings.services.lease_ttl_s

    def register(self, client_id: str, *, pid: int | None = None, started: float = 0.0) -> Lease:
        """Register or renew (the heartbeat is the same call), so a returning window revives its lease."""
        now = self._clock()
        lease = self.leases.get(client_id) or Lease(client_id, started=started or now)
        lease.pid = pid if pid is not None else lease.pid
        lease.renewed = now
        self.leases[client_id] = lease
        return lease

    def unregister(self, client_id: str) -> bool:
        return self.leases.pop(client_id, None) is not None

    def _expired(self, lease: Lease, now: float) -> bool:
        if now - lease.renewed > self.ttl_s:
            return True
        return lease.pid is not None and not self._alive(lease.pid)

    def active(self) -> dict[str, Lease]:
        """Live leases only; a lapsed TTL or a dead PID is dropped here."""
        now = self._clock()
        self.leases = {k: v for k, v in self.leases.items() if not self._expired(v, now)}
        return self.leases

    def snapshot(self) -> dict[str, dict]:
        return {k: v.public() for k, v in self.active().items()}


class IdleShutdown:
    """Grace timer for the last client's departure: schedule, cancel, fire — one tick at a time."""

    def __init__(self, *, grace_s: float, enabled: bool = True, clock: Callable[[], float] = time.monotonic,
                 on_idle: Callable[[], None] | None = None):
        self.grace_s, self.enabled, self._clock, self._on_idle = grace_s, enabled, clock, on_idle
        self.deadline: float | None = None
        self.fired = False

    def tick(self, active: int) -> bool:
        """True the one time it fires. A client arriving before the deadline cancels it."""
        if not self.enabled or self.fired:
            return False
        if active > 0:
            self.deadline = None
            return False
        now = self._clock()
        if self.deadline is None:
            self.deadline = now + self.grace_s
            return False
        if now < self.deadline:
            return False
        self.fired = True
        if self._on_idle:
            self._on_idle()
        return True


def enabled_for(settings: Settings) -> bool:
    """Idle shutdown is on for `clients` mode only; `persistent` services run until stopped."""
    return settings.services.idle_shutdown and services.mode_of(settings) != "persistent"
