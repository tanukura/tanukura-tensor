"""Local host memory guard: is it safe to load (or keep running) something on the local host?

A Windows host crashed (dwm 0xc00001ad) when commit charge hit ~95.8 GB of its limit
with WSL (vmmem) ~21 GB + LM Studio ~17.7 GB + ComfyUI ~15 GB. So the guard
looks at the *commit* headroom, not just free RAM, plus VRAM and the two big
known neighbours. Probes are read-only and hidden; all fail soft to None.
"""

from __future__ import annotations

import ctypes
import json
import time
import socket
from dataclasses import asdict, dataclass, field

from tanukura_tensor.config import LocalCfg
from tanukura_tensor.probes import IS_WINDOWS, run_hidden

GB = 1024**3


@dataclass
class LocalMemory:
    total_ram_gb: float | None = None
    free_ram_gb: float | None = None
    commit_limit_gb: float | None = None
    commit_used_gb: float | None = None
    commit_free_gb: float | None = None
    vram_total_gb: float | None = None
    vram_used_gb: float | None = None
    gpu_util: float | None = None
    gpu_name: str | None = None
    gpu_temp_c: float | None = None
    compute_cap: str | None = None
    hostname: str | None = None
    vmmem_gb: float | None = None
    comfyui_gb: float | None = None
    lmstudio_gb: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def vram_free_gb(self) -> float | None:
        if self.vram_total_gb is None or self.vram_used_gb is None:
            return None
        return self.vram_total_gb - self.vram_used_gb

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vram_free_gb"] = self.vram_free_gb
        return d


def _win_memory(mem: LocalMemory) -> None:
    """GlobalMemoryStatusEx: no process spawn. ullTotalPageFile is the commit limit."""

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
        mem.notes.append("GlobalMemoryStatusEx failed")
        return
    mem.total_ram_gb = st.ullTotalPhys / GB
    mem.free_ram_gb = st.ullAvailPhys / GB
    mem.commit_limit_gb = st.ullTotalPageFile / GB
    mem.commit_free_gb = st.ullAvailPageFile / GB
    mem.commit_used_gb = mem.commit_limit_gb - mem.commit_free_gb


def parse_nvidia_smi(text: str) -> dict | None:
    """First GPU line of `name, mem.used MiB, mem.total MiB, util %[, temp C[, compute cap]]`."""
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                out = {"gpu_name": parts[0], "vram_used_gb": float(parts[1]) / 1024,
                       "vram_total_gb": float(parts[2]) / 1024, "gpu_util": float(parts[3])}
            except ValueError:
                continue
            if len(parts) >= 5:
                try:
                    out["gpu_temp_c"] = float(parts[4])
                except ValueError:
                    pass
            if len(parts) >= 6 and parts[5]:
                out["compute_cap"] = parts[5]
            return out
    return None


_PS_PROCS = r"""
$o=@{}
$v=Get-Process -Name vmmem,vmmemWSL -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum
$o.vmmem=$v.Sum
$c=Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'ComfyUI' }
$o.comfyui=($c | Measure-Object WorkingSetSize -Sum).Sum
$l=Get-Process -Name 'LM Studio','llama-server','lms' -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum
$o.lmstudio=$l.Sum
$o | ConvertTo-Json -Compress
"""


def parse_proc_json(text: str) -> dict[str, float | None]:
    try:
        raw = json.loads(text)
    except ValueError:
        return {}
    return {k: (float(raw[k]) / GB if raw.get(k) else 0.0) for k in ("vmmem", "comfyui", "lmstudio") if k in raw}


_PROCS_CACHE: dict = {"ts": 0.0, "procs": {}}


def _procs(max_age_s: float) -> dict:
    """vmmem/ComfyUI/LM Studio working sets; the PowerShell CIM query is slow, so it is cached."""
    now = time.monotonic()
    if max_age_s and _PROCS_CACHE["ts"] and now - _PROCS_CACHE["ts"] < max_age_s:
        return _PROCS_CACHE["procs"]
    done = run_hidden(["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_PROCS], timeout=15)
    procs = parse_proc_json(done.stdout) if done and done.returncode == 0 else {}
    _PROCS_CACHE.update(ts=now, procs=procs)
    return procs


def read_local_memory(*, procs_max_age_s: float = 0.0) -> LocalMemory:
    mem = LocalMemory(hostname=socket.gethostname())
    if IS_WINDOWS:
        _win_memory(mem)
        procs = _procs(procs_max_age_s)
        mem.vmmem_gb, mem.comfyui_gb, mem.lmstudio_gb = procs.get("vmmem"), procs.get("comfyui"), procs.get("lmstudio")
    else:
        mem.notes.append("not Windows: commit/process probes skipped")
    smi = run_hidden(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,compute_cap",
                      "--format=csv,noheader,nounits"], timeout=6)
    gpu = parse_nvidia_smi(smi.stdout) if smi and smi.returncode == 0 else None
    if gpu:
        for k, v in gpu.items():
            setattr(mem, k, v)
    else:
        mem.notes.append("nvidia-smi unavailable")
    return mem


@dataclass
class GuardResult:
    ok: bool
    reasons: list[str]


def guard(mem: LocalMemory, cfg: LocalCfg, *, need_ram_gb: float = 0.0, need_vram_gb: float = 0.0,
          vram_free_gb: float | None = None) -> GuardResult:
    """Pass/fail for putting `need_*` more GB on the local host. Unknown readings fail closed.

    `vram_free_gb` overrides the measured free VRAM: a swap unloads the running local model
    first, so the caller judges against the card's total instead of what is free right now.
    """
    reasons: list[str] = []
    if mem.commit_free_gb is None:
        reasons.append("commit headroom unknown")
    elif mem.commit_free_gb - need_ram_gb < cfg.min_commit_headroom_gb:
        reasons.append(f"commit headroom {mem.commit_free_gb:.1f} GB - need {need_ram_gb:.1f} "
                       f"< floor {cfg.min_commit_headroom_gb:.1f} GB")
    if mem.free_ram_gb is not None and mem.free_ram_gb - need_ram_gb < cfg.min_free_ram_gb:
        reasons.append(f"free RAM {mem.free_ram_gb:.1f} GB - need {need_ram_gb:.1f} < floor {cfg.min_free_ram_gb:.1f} GB")
    if need_vram_gb:
        free_v = mem.vram_free_gb if vram_free_gb is None else vram_free_gb
        if free_v is None:
            reasons.append("VRAM unknown")
        elif free_v - need_vram_gb < cfg.vram_margin_gb:
            reasons.append(f"VRAM free {free_v:.1f} GB - need {need_vram_gb:.1f} < margin {cfg.vram_margin_gb:.1f} GB")
    if (mem.comfyui_gb or 0) > 8 and reasons:
        reasons.append(f"hint: ComfyUI holds {mem.comfyui_gb:.1f} GB (POST /free to release)")
    if (mem.vmmem_gb or 0) > 16 and reasons:
        reasons.append(f"hint: WSL vmmem holds {mem.vmmem_gb:.1f} GB (cap it in .wslconfig)")
    return GuardResult(ok=not [r for r in reasons if not r.startswith("hint:")], reasons=reasons)
