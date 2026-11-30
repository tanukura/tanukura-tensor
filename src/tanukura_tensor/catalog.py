"""Model catalog built from what is actually on disk, and which engines can load each.

Sources (all read-only):
- each GB10 node, ONE ssh pass: ~/models/* (the vLLM containers mount it at /models),
  ~/.cache/huggingface/hub/models--* (snapshot config.json, size with -L so blobs count),
  and the serve flags of old vLLM containers (`docker inspect`), so a model that was
  served before gets the same parsers / max-model-len again.
- the local host: the GGUFs under LM Studio's models dir (no `lms` process is started for this).

Result is cached in state/catalog.json and merged with the models in tensor.toml by
`all_models()`. Each entry says, per engine, ok or why not; a model with an unknown or
non-permissive license is marked `license_ok: false` (only MIT / Apache-2.0 are allowed).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from tanukura_tensor import probes
from tanukura_tensor.config import ModelCfg, Settings

ALLOWED_LICENSES = ("MIT", "Apache-2.0")
STUB_BYTES = 100 * 1024**2  # below this a "model" dir is a stub (config only, no weights)
GB = 1024**3

_SCAN = r"""
cfg() { python3 - "$1" <<'PY' 2>/dev/null
import json, sys
try:
    c = json.load(open(sys.argv[1]))
except Exception:
    print("?|?"); raise SystemExit
q = (c.get("quantization_config") or {}).get("quant_method") or ""
print(f"{q}|{','.join(c.get('architectures') or [])}")
PY
}
lic() { d="$1"; l=""; [ -f "$d/LICENSE" ] && l=$(head -c 600 "$d/LICENSE" | tr '\n|' '  ');
  [ -z "$l" ] && [ -f "$d/README.md" ] && l=$(grep -m1 -i '^license:' "$d/README.md" | tr '|' ' '); echo "$l"; }
for d in "$HOME"/models/*/; do
  [ -d "$d" ] || continue; n=$(basename "$d"); s=$(du -sbL "$d" 2>/dev/null | cut -f1)
  echo "M|models|$n|${s:-0}|$(cfg "$d/config.json")|$(lic "$d")"
done
for d in "$HOME"/.cache/huggingface/hub/models--*/; do
  [ -d "$d" ] || continue; n=$(basename "$d"); s=$(du -sbL "$d" 2>/dev/null | cut -f1)
  snap=$(ls -d "$d"snapshots/*/ 2>/dev/null | head -1)
  echo "M|hf|$n|${s:-0}|$(cfg "${snap}config.json")|$(lic "${snap%/}")|${snap#$d}"
done
for c in $(docker ps -a --format '{{.Names}}' 2>/dev/null); do
  echo "C|$c|$(docker inspect --format '{{.Config.Image}}|{{json .Config.Cmd}}' "$c" 2>/dev/null)"
done
"""


def license_of(text: str) -> str:
    t = text.lower()
    if "apache" in t:
        return "Apache-2.0"
    if "mit license" in t or re.search(r"license:\s*mit\b", t) or t.strip() == "mit":
        return "MIT"
    return "unknown"


def _redact(argv: list[str]) -> list[str]:
    """Drop values of secret-looking flags; old containers must never leak a token into the cache."""
    out, skip = [], False
    for a in argv:
        if skip:
            out.append("<redacted>")
            skip = False
            continue
        if a in ("--token", "--api-key", "--hf-token") or a.startswith(("--api-key=", "--token=")):
            skip = "=" not in a
            out.append(a.split("=", 1)[0] + ("=<redacted>" if "=" in a else ""))
            continue
        out.append(re.sub(r"\b(hf|sk)_[A-Za-z0-9_-]{8,}", "<redacted>", a))
    return out


_DROP_FLAGS = {"--host", "--port"}  # these come from the target, not the old container


def harvest_flags(cmd: list[str]) -> tuple[str, str, list[str]] | None:
    """`vllm serve /models/X --served-model-name=x ...` -> (container path, served name, flags)."""
    if len(cmd) < 3 or cmd[0] != "vllm" or cmd[1] != "serve":
        return None
    path, served, flags = cmd[2], "", []
    it = iter(cmd[3:])
    for a in it:
        key, eq, val = a.partition("=")
        if key == "--served-model-name":
            served = val if eq else next(it, "")
        elif key in _DROP_FLAGS:
            if not eq:
                next(it, None)
        else:
            flags.append(a)
    return path, served, flags


def checkpoint_id(path: str) -> str:
    """Container path -> checkpoint identity: an HF repo dir and any of its snapshots are one
    checkpoint (the scan may see the repo dir while tensor.toml names a snapshot)."""
    p = path.rstrip("/")
    return p.split("/snapshots/", 1)[0]


def engines_for(entry: dict, settings: Settings) -> dict[str, str]:
    """Per engine: "ok" or the reason it cannot load this entry."""
    fmt, size = entry.get("format", ""), entry.get("size_bytes", 0)
    stub = size < STUB_BYTES
    tf_models = {checkpoint_id(settings.models[e.model].path) for e in settings.engines.values()
                 if e.kind == "tensorfold" and e.model in settings.models}
    out: dict[str, str] = {}
    if stub:
        return {k: "stub: no weights on disk" for k in ("tensorfold", "vllm", "lmstudio")}
    if fmt == "gguf":
        return {"lmstudio": "ok", "vllm": "GGUF: use LM Studio", "tensorfold": "GGUF: use LM Studio"}
    is_exl3 = fmt == "exl3"
    out["tensorfold"] = ("ok" if checkpoint_id(entry.get("container_path", "")) in tf_models
                         else "TensorFold image only serves DeepSeek-V4.1 EXL3")
    out["vllm"] = "vLLM cannot load EXL3" if is_exl3 else "ok"
    out["lmstudio"] = "LM Studio loads GGUF (not safetensors) on the local host"
    return out


def parse_scan(node: str, text: str) -> tuple[list[dict], dict[str, tuple[str, list[str]]]]:
    """Scan output -> (entries, harvested vLLM flags by container model path)."""
    entries, flags = [], {}
    for line in text.splitlines():
        parts = line.split("|")
        if parts[0] == "M" and len(parts) >= 7:
            kind, name, size = parts[1], parts[2], int(parts[3] or 0)
            quant, arch, lic = parts[4], parts[5], parts[6]
            if kind == "models":
                container_path, label = f"/models/{name}", name
            else:
                snap = parts[7].strip("/") if len(parts) > 7 else ""
                container_path = f"/hf/hub/{name}/{snap}" if snap else f"/hf/hub/{name}"
                label = name.removeprefix("models--").replace("--", "/")
            fmt = "exl3" if (quant == "exl3" or "exl3" in name.lower()) else (quant or "safetensors")
            entries.append({"node": node, "source": kind, "name": label, "dir": name, "size_bytes": size,
                            "format": fmt, "arch": arch, "license": license_of(lic), "container_path": container_path})
        elif parts[0] == "C" and len(parts) >= 4:
            try:
                cmd = _redact(json.loads(parts[3]))
            except ValueError:
                continue
            h = harvest_flags(cmd)
            if h:
                flags[h[0]] = (h[1], h[2])
    return entries, flags


def scan_lmstudio(models_dir: str) -> list[dict]:
    root = Path(models_dir).expanduser() if models_dir else None
    if not root or not root.is_dir():
        return []
    out = []
    for f in sorted(root.rglob("*.gguf")):
        if "mmproj" in f.name.lower():
            continue
        try:
            size = f.stat().st_size  # follows the symlink into F:\MODELS
        except OSError:
            continue
        rel = f.relative_to(root).as_posix()
        out.append({"node": "local-gpu", "source": "lmstudio", "name": f.stem, "dir": rel, "size_bytes": size,
                    "format": "gguf", "arch": "", "license": "unknown", "container_path": rel})
    return out


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def build(settings: Settings, *, ssh=probes.ssh, lmstudio=scan_lmstudio) -> dict:
    entries: list[dict] = []
    flags: dict[str, tuple[str, list[str]]] = {}
    errors: dict[str, str] = {}
    for name, t in settings.targets.items():
        if t.kind != "node":
            continue
        text = ssh(t.ssh, _SCAN, timeout=120)
        if text is None:
            errors[name] = "ssh scan failed"
            continue
        e, f = parse_scan(name, text)
        entries += e
        flags.update(f)
    entries += lmstudio(settings.local.lmstudio_models_dir)
    known = {checkpoint_id(m.path): (k, m) for k, m in settings.models.items()}
    for e in entries:
        e["engines"] = engines_for(e, settings)
        hit = known.get(checkpoint_id(e["container_path"]))
        if hit:  # tensor.toml is the authority for licenses it states
            e["model_key"], e["license"] = hit[0], hit[1].license
        else:
            e["model_key"] = _key(e["name"])
        e["license_ok"] = e["license"] in ALLOWED_LICENSES
        served, fl = flags.get(e["container_path"], ("", []))
        e["served_name"] = served or (hit[1].served_name if hit else e["name"].split("/")[-1])
        e["serve_flags"] = fl
    return {"ts": time.time(), "entries": entries, "errors": errors}


def catalog_path(settings: Settings) -> Path:
    return settings.state_dir / "catalog.json"


def load(settings: Settings) -> dict | None:
    try:
        return json.loads(catalog_path(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save(settings: Settings, cat: dict) -> Path:
    p = catalog_path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cat, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


def all_models(settings: Settings, cat: dict | None = None) -> dict[str, ModelCfg]:
    """tensor.toml models plus loadable catalog entries, one key per checkpoint.

    The same checkpoint on two GB10 nodes becomes one model with both nodes listed, which is
    what lets TP2 be offered only when every member has the weights.
    """
    cat = cat if cat is not None else (load(settings) or {"entries": []})
    out = {k: m.model_copy(deep=True) for k, m in settings.models.items()}
    for e in cat.get("entries", []):
        ok = [eng for eng, why in e.get("engines", {}).items() if why == "ok"]
        if not ok:
            continue
        key = e["model_key"]
        node = e["node"]
        on_node = (t := settings.targets.get(node)) is not None and t.kind == "node"
        if key in out:
            if on_node and node not in out[key].nodes:
                out[key].nodes.append(node)
            continue
        out[key] = ModelCfg(served_name=e["served_name"], path=e["container_path"],
                            size_gb=round(e["size_bytes"] / GB, 2), license=e["license"],
                            kv_overhead_gb=8 if e["size_bytes"] > 20 * GB else 2, runtimes=ok,
                            nodes=[node] if on_node else [], serve_flags=e.get("serve_flags", []))
    return out


def rows(settings: Settings, cat: dict | None) -> list[dict]:
    """Flat table for CLI/drawer: one row per checkpoint per node."""
    out = []
    for e in (cat or {}).get("entries", []):
        eng = e.get("engines", {})
        out.append({"node": e["node"], "model": e["model_key"], "size_gb": round(e["size_bytes"] / GB, 1),
                    "format": e["format"], "license": e["license"] + ("" if e.get("license_ok") else " (!)"),
                    "can_load": ",".join(k for k, v in eng.items() if v == "ok") or "none",
                    "cannot": "; ".join(f"{k}: {v}" for k, v in eng.items() if v != "ok")})
    return out
