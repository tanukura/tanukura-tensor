"""Who is who: hostnames and hardware models are discovered, never configured.

Every node's persistent agent prints one identity line when it connects (see
`agent.agent_script`), and the local host reports its own through `localhost`:

    I <hostname>|<board>|<gpu name>, <compute capability>

From that the drawer, the CLI and the MCP tools name things the way the hardware does:
a GB10 node by its hostname, a TP group by its board model ("GB10 TP2"), the local GPU
by its hostname with its model and architecture ("RTX 5060 Ti · Blackwell sm_120").
A target's `label` in tensor.toml overrides the discovered name; its key is only an id.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from tanukura_tensor.config import Settings

# Compute-capability major -> architecture (8.9 is Ada, the one minor that differs).
_ARCH = {12: "Blackwell", 10: "Blackwell", 9: "Hopper", 8: "Ampere", 7: "Volta/Turing"}


def arch_of(compute_cap: str | None) -> str:
    try:
        major, _, minor = str(compute_cap).partition(".")
        if (int(major), int(minor or 0)) == (8, 9):
            return "Ada"
        return _ARCH.get(int(major), "")
    except ValueError:
        return ""


def short_gpu(name: str | None) -> str:
    out = (name or "").strip()
    for prefix in ("NVIDIA ", "GeForce "):
        out = out.removeprefix(prefix)
    return out


@dataclass(frozen=True)
class Identity:
    hostname: str = ""
    board: str = ""
    gpu: str = ""
    compute_cap: str = ""

    @property
    def model(self) -> str:
        """The equipment model: GB10 for a DGX Spark-class board, else the GPU's own name."""
        if "GB10" in self.gpu.upper() or "DGX SPARK" in self.board.upper():
            return "GB10"
        return short_gpu(self.gpu)

    @property
    def arch(self) -> str:
        return arch_of(self.compute_cap)

    @property
    def device(self) -> str:
        """`GB10 · Blackwell sm_121`, as much of it as is known."""
        sm = f"sm_{self.compute_cap.replace('.', '')}" if self.compute_cap else ""
        tail = " ".join(x for x in (self.arch, sm) if x)
        return " · ".join(x for x in (self.model, tail) if x)

    def public(self) -> dict:
        return asdict(self) | {"model": self.model, "arch": self.arch, "device": self.device}


def parse_identity(line: str) -> Identity | None:
    """`I host|board|gpu, cc` -> Identity; None for anything else."""
    if not line.startswith("I "):
        return None
    host, _, rest = line[2:].partition("|")
    board, _, gpu = rest.partition("|")
    name, _, cc = gpu.rpartition(",") if "," in gpu else (gpu, "", "")
    return Identity(host.strip(), board.strip(), name.strip(), cc.strip())


def from_dict(d: dict | None) -> Identity | None:
    if not d:
        return None
    return Identity(**{k: str(d.get(k) or "") for k in ("hostname", "board", "gpu", "compute_cap")})


def labels(settings: Settings, idents: dict[str, Identity | None]) -> dict[str, dict]:
    """{target: {label, model, device, hostname}} for every configured target.

    Falls back to the target's id while its node has not reported yet (first seconds,
    or the node is down), so nothing is ever blank.
    """
    out: dict[str, dict] = {}
    for name, t in settings.targets.items():
        if t.kind == "node-tp":
            continue
        ident = idents.get(name)
        host = ident.hostname if ident else ""
        out[name] = {"label": t.label or host or name, "hostname": host,
                     "model": ident.model if ident else "", "device": ident.device if ident else ""}
    for name, t in settings.targets.items():
        if t.kind != "node-tp":
            continue
        models = {out[m]["model"] for m in t.members if m in out and out[m]["model"]}
        model = models.pop() if len(models) == 1 else ("mixed" if models else "")
        n = len(t.members)
        out[name] = {"label": t.label or (f"{model} TP{n}" if model else f"TP{n}"), "hostname": "",
                     "model": model, "device": f"{n}× {model}" if model else "",
                     "members": [out[m]["label"] for m in t.members if m in out]}
    return out
