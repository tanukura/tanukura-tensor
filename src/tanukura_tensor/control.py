"""Model control: resolve target (force TP2 when one node can't hold it), preflight, plan.

Shared by the CLI (`swap` / `unload`), MCP (`tensor_plan_swap`, dry-run only) and the
Bento `/t tensor` command (which shells out to the CLI). `run_swap` is the ONLY place a
plan is executed, and it refuses unless every gate passes:
  1. execute=True (the CLI's --execute),
  2. preflight ok (fits, engine can load it, weights on every node, license, not busy),
  3. confirm_stop names exactly the running deployments the plan stops.
"""

from __future__ import annotations

from dataclasses import asdict

from tanukura_tensor import backends, catalog, monitor, targets
from tanukura_tensor.config import Settings


def current_deployments(settings: Settings, *, live: bool = True) -> tuple[dict, str]:
    """From docker on the GB10 nodes (one ssh each) when reachable, else the last recorded file."""
    if live:
        nodes = monitor.one_shot_nodes(settings)
        found = backends.discover(settings, {n: st.containers for n, st in nodes.items()})
        if found is not None:
            backends.save_deployments(settings, found)
            return found, "docker"
    return backends.load_deployments(settings), "file"


def auto_target(settings: Settings, m) -> str:
    """`auto`: the local host for LM Studio models, else the first single GB10 node holding the weights
    (needs_tp then promotes it to the TP group if it does not fit), else the TP group."""
    kinds = {name: t.kind for name, t in settings.targets.items()}
    if "lmstudio" in m.runtimes and not (set(m.runtimes) - {"lmstudio"}):
        return next((n for n, k in kinds.items() if k == "lmstudio"), "local-gpu")
    for node in m.nodes:
        if kinds.get(node) == "node":
            return node
    tp = next((n for n, k in kinds.items() if k == "node-tp"), None)
    single = next((n for n, k in kinds.items() if k == "node"), None)
    if "tensorfold" in m.runtimes and tp:
        return tp
    return single or tp or next(iter(kinds))


def prepare_swap(settings: Settings, target: str, model_key: str, *, force_tp: bool = True,
                 context_length: int = 32768, deployments: dict | None = None, preflight_fn=targets.preflight) -> dict:
    models = catalog.all_models(settings)
    if target == "auto" and model_key in models:
        target = auto_target(settings, models[model_key])
    if target not in settings.targets:
        raise ValueError(f"unknown target {target!r}; targets: {sorted(settings.targets)}")
    if model_key not in models:
        raise ValueError(f"unknown model {model_key!r}; models: {sorted(models)}")
    notes = []
    tp = targets.needs_tp(settings, target, models[model_key]) if force_tp else None
    if tp:
        notes.append(f"{model_key} does not fit one node; forced {tp}")
        target = tp
    if deployments is None:
        deployments, source = current_deployments(settings)
    else:
        source = "given"
    leases = monitor.leases_for(settings)
    pf = preflight_fn(settings, target, model_key, leases, models=models, swap=True)
    plan = backends.plan_swap(settings, target, model_key, models=models, deployments=deployments,
                              context_length=context_length)
    approve = f"tanukura-tensor swap {target} {model_key} --execute"
    if plan.stops:
        approve += f" --confirm-stop {','.join(plan.stops)}"
    return {"target": target, "model": model_key, "notes": notes, "deployments": deployments,
            "deployment_source": source, "preflight": asdict(pf), "plan": plan, "approve_command": approve,
            "models": models}


def run_swap(settings: Settings, prep: dict, *, execute: bool, confirm_stop: str = "", runner=None) -> list[str]:
    plan: targets.Plan = prep["plan"]
    if not execute:
        raise PermissionError("dry-run: pass --execute to run this plan")
    pf = prep["preflight"]
    if not pf["ok"]:
        raise PermissionError(f"preflight failed: fits={pf['fits']} busy={pf['busy']} checks={pf['checks']}")
    want = {x for x in confirm_stop.split(",") if x}
    if set(plan.stops) != want:
        raise PermissionError(f"this plan stops {plan.stops or 'nothing'}; pass --confirm-stop "
                              f"{','.join(plan.stops)} to allow it" if plan.stops else "unexpected --confirm-stop")
    out = targets.execute(settings, plan, monitor.leases_for(settings), runner=runner)
    backends.record_after(settings, plan, prep["models"])
    return out
