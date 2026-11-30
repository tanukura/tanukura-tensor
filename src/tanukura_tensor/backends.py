"""Engine backends: what is deployed where, and the exact swap/unload steps.

Three engines, one plan shape (targets.Plan):
- tensorfold : the DeepSeek-V4.1 TP2 pair, owned by its own launcher on the head
               (`~/dsv41/start.sh` / `stop.sh`). Its containers run with --rm, so a stop
               deletes them and `docker start` has nothing to start (learned on the first
               real swap, 2026-11-30). start.sh starts the worker first, refuses to start
               without MIN_AVAIL_GIB free on each GB10 node, smoke-tests both ranks and returns
               when the server is LIVE; stop.sh saves each rank's log, then removes both.
- vllm       : `docker run` of the NVIDIA vLLM image (the same one the old
               vllm-qwen3-coder / vllm-gpt-oss-120b containers used), labelled
               tanukura.target / tanukura.model / tanukura.engine so discovery knows it.
               TP2 = mp executor over the RoCE link, worker (headless) first.
- lmstudio   : `lms load` / `lms unload` on the local host.

Every swap ends with a `wait` step: poll /v1/models until the served name appears
and /health stops warming. That is the moment the drawer's dot turns green.

Deployments (state/deployment.json) are refreshed from the telemetry agent's
`docker ps`, so the file is only a fallback when the GB10 nodes can't be reached.
"""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path

from tanukura_tensor.config import EngineCfg, ModelCfg, Settings
from tanukura_tensor.targets import Plan, Step, engine_for, members

LABEL = "tanukura"


# --- deployments -------------------------------------------------------------

def deployment_path(settings: Settings) -> Path:
    return settings.state_dir / "deployment.json"


def load_deployments(settings: Settings) -> dict[str, dict]:
    try:
        data = json.loads(deployment_path(settings).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_deployments(settings: Settings, deps: dict[str, dict]) -> None:
    p = deployment_path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(deps, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def discover(settings: Settings, containers: dict[str, list[dict] | None]) -> dict[str, dict] | None:
    """Running containers per node -> {target: deployment}; None while any node is unknown."""
    if not containers or any(v is None for v in containers.values()):
        return None
    out: dict[str, dict] = {}
    for eng in settings.engines.values():
        if eng.kind != "tensorfold" or not eng.containers:
            continue
        up = all(any(c["name"] == cname for c in containers.get(node) or []) for node, cname in eng.containers.items())
        if up:
            m = settings.models.get(eng.model)
            out[eng.group] = {"engine": "tensorfold", "model": eng.model, "nodes": list(eng.containers),
                              "served_name": m.served_name if m else eng.model}
    for node, cs in containers.items():
        for c in cs or []:
            lab = c.get("labels") or {}
            tgt = lab.get(f"{LABEL}.target")
            if not tgt or tgt not in settings.targets:
                continue
            d = out.setdefault(tgt, {"engine": lab.get(f"{LABEL}.engine", "vllm"), "model": lab.get(f"{LABEL}.model", ""),
                                     "nodes": [], "served_name": lab.get(f"{LABEL}.served", "")})
            if node not in d["nodes"]:
                d["nodes"].append(node)
    return out


def record_after(settings: Settings, plan: Plan, models: dict[str, ModelCfg]) -> dict[str, dict]:
    """Update deployment.json after a successful plan (discovery will confirm it on the next tick)."""
    deps = {k: v for k, v in load_deployments(settings).items() if k not in plan.stops}
    if plan.action == "unload":
        deps.pop(plan.target, None)
    else:
        m = models[plan.model]
        deps[plan.target] = {"engine": engine_for(settings, plan.target, plan.model), "model": plan.model,
                             "nodes": members(settings, plan.target), "served_name": m.served_name, "since": time.time()}
    save_deployments(settings, deps)
    return deps


# --- step builders -------------------------------------------------------------

def _engine(settings: Settings, kind: str) -> EngineCfg:
    for e in settings.engines.values():
        if e.kind == kind:
            return e
    raise KeyError(f"no [engines] entry of kind {kind!r} in tensor.toml")


def _ssh(settings: Settings, node: str) -> str:
    return settings.targets[node].ssh


def _mount(m: str) -> str:
    """`~/x:/y` -> `-v "$HOME/x:/y"` (quoted, but $HOME still expands on the node)."""
    m = "$HOME" + m[1:] if m.startswith("~") else m
    return f'-v "{m}"'


def _tf_head(settings: Settings, eng: EngineCfg) -> str:
    if not (eng.head and eng.start_cmd and eng.stop_cmd):
        raise ValueError("[engines.tensorfold] needs head, start_cmd and stop_cmd (the launcher's start.sh / stop.sh)")
    return _ssh(settings, eng.head)


def tensorfold_stop(settings: Settings, eng: EngineCfg) -> list[Step]:
    """One step on the head: stop.sh stops both ranks (STOP_TIMEOUT each) and removes them."""
    return [Step(_tf_head(settings, eng), f"export STOP_TIMEOUT={int(eng.stop_timeout_s)}; {eng.stop_cmd}",
                 "stop both TensorFold ranks (stop.sh on the head; keeps their logs)", timeout_s=2 * eng.stop_timeout_s + 120)]


def tensorfold_start(settings: Settings, eng: EngineCfg) -> list[Step]:
    """One step on the head: start.sh (worker first, memory check, smoke test, returns when LIVE).

    Its output goes to `start_log` on the head and stdin is /dev/null, so the log follower it
    runs in the background can't hold the ssh session open; the tail comes back either way."""
    log = eng.start_log
    cmd = (f'mkdir -p "$(dirname "{log}")"; {eng.start_cmd} > "{log}" 2>&1 < /dev/null; rc=$?; '
           f'tail -n 30 "{log}"; exit $rc')
    return [Step(_tf_head(settings, eng), cmd, "start both TensorFold ranks (start.sh on the head, worker first)",
                 timeout_s=eng.ready_timeout_s)]


def vllm_stop(settings: Settings, node: str) -> Step:
    eng = _engine(settings, "vllm")
    c = shlex.quote(eng.container)
    return Step(_ssh(settings, node), f"docker stop -t {eng.stop_timeout_s} {c} && docker rm {c}",
                f"stop + remove {eng.container} on {node}")


def vllm_run(settings: Settings, target: str, model_key: str, m: ModelCfg, node: str, *,
             rank: int | None = None, nnodes: int = 1) -> Step:
    """One `docker run` of vLLM on `node`; rank/nnodes set for the TP2 group."""
    eng, cl = _engine(settings, "vllm"), settings.cluster
    port = settings.targets[target].port
    labels = {f"{LABEL}.target": target, f"{LABEL}.model": model_key, f"{LABEL}.engine": "vllm",
              f"{LABEL}.served": m.served_name}
    env = dict(eng.env) | (cl.nccl_env if nnodes > 1 else {})
    serve = ["vllm", "serve", m.path, "--served-model-name", m.served_name]
    if nnodes > 1:
        serve += ["--tensor-parallel-size", str(nnodes), "--pipeline-parallel-size", "1",
                  "--distributed-executor-backend", "mp", "--nnodes", str(nnodes), "--node-rank", str(rank),
                  "--master-addr", cl.master_addr, "--master-port", str(cl.master_port)]
    if rank:  # workers serve no API
        serve.append("--headless")
    else:
        serve += ["--host", "0.0.0.0", "--port", str(port)]
    serve += [*cl.serve_flags, *m.serve_flags]
    parts = ["docker", "run", "-d", "--name", eng.container, *eng.docker_args]
    parts += [f"--label={k}={v}" for k, v in labels.items()]
    parts += [f"-e={k}={v}" for k, v in sorted(env.items())]
    cmd = " ".join(shlex.quote(p) for p in parts)
    cmd += " " + " ".join(_mount(x) for x in eng.mounts)
    cmd += " " + shlex.quote(eng.image) + " " + " ".join(shlex.quote(a) for a in serve)
    role = "single node" if nnodes == 1 else (f"worker rank {rank}, headless" if rank else "head rank 0, serves the API")
    return Step(_ssh(settings, node), f"docker rm -f {shlex.quote(eng.container)} >/dev/null 2>&1; {cmd}",
                f"vLLM {role} on {node}")


def lms_load(settings: Settings, m: ModelCfg, context_length: int) -> Step:
    argv = [settings.local.lms_exe, "load", m.path, "--gpu", "max", "--context-length", str(context_length),
            "--identifier", m.served_name, "-y"]
    return Step("local", " ".join(shlex.quote(a) for a in argv), "LM Studio CLI load", argv)


def lms_unload(settings: Settings, served_name: str) -> Step:
    argv = [settings.local.lms_exe, "unload", served_name]
    return Step("local", " ".join(shlex.quote(a) for a in argv), f"LM Studio CLI unload {served_name}", argv)


def stop_steps(settings: Settings, target: str, dep: dict) -> list[Step]:
    if dep["engine"] == "tensorfold":
        return tensorfold_stop(settings, _engine(settings, "tensorfold"))
    if dep["engine"] == "lmstudio":
        return [lms_unload(settings, dep.get("served_name") or dep.get("model", ""))]
    nodes = dep.get("nodes") or members(settings, target)
    return [vllm_stop(settings, n) for n in nodes]


def start_steps(settings: Settings, target: str, dep: dict, models: dict[str, ModelCfg]) -> list[Step]:
    """Recreate a recorded deployment (used for rollback text)."""
    if dep["engine"] == "tensorfold":
        return tensorfold_start(settings, _engine(settings, "tensorfold"))
    m = models.get(dep.get("model", ""))
    if m is None:
        return [Step("local", f"# re-run: tanukura-tensor swap {target} {dep.get('model')}", "recreate by hand")]
    return swap_core(settings, target, dep["model"], m, context_length=32768)


def swap_core(settings: Settings, target: str, model_key: str, m: ModelCfg, *, context_length: int) -> list[Step]:
    """Start steps for `model_key` on `target`, without stops or the wait."""
    t = settings.targets[target]
    engine = engine_for(settings, target, model_key)
    if t.kind == "lmstudio":
        return [lms_load(settings, m, context_length)]
    if engine == "tensorfold":
        return tensorfold_start(settings, _engine(settings, "tensorfold"))
    nodes = members(settings, target)
    if len(nodes) == 1:
        return [vllm_run(settings, target, model_key, m, nodes[0])]
    head, *workers = nodes
    steps = [vllm_run(settings, target, model_key, m, w, rank=r, nnodes=len(nodes)) for r, w in enumerate(workers, 1)]
    steps.append(vllm_run(settings, target, model_key, m, head, rank=0, nnodes=len(nodes)))
    return steps


def _nodes_of(settings: Settings, target: str, dep: dict) -> set[str]:
    return set(dep.get("nodes") or (members(settings, target) if target in settings.targets else []))


def plan_swap(settings: Settings, target: str, model_key: str, *, models: dict[str, ModelCfg],
              deployments: dict[str, dict], context_length: int = 32768) -> Plan:
    """Stop whatever holds the target's nodes, start `model_key`, wait until it is ready."""
    t, m = settings.targets[target], models[model_key]
    nodes = set(members(settings, target)) if t.kind != "lmstudio" else {target}
    stops = sorted(k for k, d in deployments.items() if k == target or nodes & _nodes_of(settings, k, d))
    steps: list[Step] = []
    for k in stops:
        steps += stop_steps(settings, k, deployments[k])
    steps += swap_core(settings, target, model_key, m, context_length=context_length)
    eng_cfg = next((e for e in settings.engines.values() if e.kind == engine_for(settings, target, model_key)), None)
    timeout = eng_cfg.ready_timeout_s if eng_cfg else 600
    steps.append(Step("wait", f"GET {t.api}/models until it lists {m.served_name} (<= {timeout}s)",
                      "wait until ready (dot turns green)", wait={"api": t.api, "model": m.served_name, "timeout_s": timeout}))
    rollback: list[Step] = []
    if stops:
        new_dep = {"engine": engine_for(settings, target, model_key), "model": model_key, "nodes": sorted(nodes),
                   "served_name": m.served_name}
        rollback = stop_steps(settings, target, new_dep)
        for k in stops:
            rollback += start_steps(settings, k, deployments[k], models)
    lease_nodes = sorted(nodes.union(*(_nodes_of(settings, k, deployments[k]) for k in stops)))
    docs = [f"engine: {engine_for(settings, target, model_key)}; {m.size_gb} GB {m.license}"]
    if len(nodes) > 1 and engine_for(settings, target, model_key) == "vllm":
        docs.append("vLLM TP: mp executor with --nnodes/--node-rank over the RoCE link; worker starts first (headless).")
    return Plan("swap", target, model_key, steps, docs=docs, stops=stops, rollback=rollback, leases=lease_nodes)


def plan_unload(settings: Settings, target: str, *, deployments: dict[str, dict]) -> Plan:
    dep = deployments.get(target)
    if dep is None:
        return Plan("unload", target, "", [], docs=[f"nothing recorded as deployed on {target}"])
    return Plan("unload", target, dep.get("model", ""), stop_steps(settings, target, dep), stops=[target],
                leases=sorted(dep.get("nodes") or members(settings, target)))
