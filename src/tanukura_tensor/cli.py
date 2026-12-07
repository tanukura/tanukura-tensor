"""`tanukura-tensor` command line.

Everything that could touch a model is dry-run unless --execute is given:
  status [--json] [--no-ssh]        aggregated snapshot (one-shot; the service keeps agents)
  serve-status                      GET /status on 127.0.0.1:8765 (drawer + Command Center poll this)
  services ensure|start|stop|restart|status [--persistent]
                                    ensure: hidden services, health-checked, idempotent (the one to call)
  targets                           list targets/engines/models from tensor.toml
  catalog [--refresh] [--json]      models on disk (GB10 nodes + LM Studio) and which engines can load them
  preflight TARGET MODEL            fit + busy checks
  swap|load TARGET MODEL [--execute] [--confirm-stop T,..] [--no-force-tp]
                                    stop what holds the nodes, start MODEL, wait until ready
  unload TARGET [--execute] [--confirm-stop TARGET]
  route --task T [--repo R]         which path would this take
  compile --task T --repo R [--execute]   dry-run shows chunks/prefix; --execute calls the GB10 nodes
  index --repo R [--execute]        list (or summarize) files missing from the blob cache
  bench [--repo R] [--execute]      prefill/decode on the GB10 node engine; writes threshold.json
  serve-bridge                      OpenAI-compatible `tanukura-tensor` model on 127.0.0.1:8766
  serve-mcp                         MCP server on stdio
  eval [--execute] [--modes ...] [--write-threshold]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from tanukura_tensor import activity, backends, bench, catalog, compiler, control, evalh, monitor, pipeline, probes, services, targets
from tanukura_tensor.config import load_settings
from tanukura_tensor.index_cache import IndexCache
from tanukura_tensor.llm import ChatClient


def _p(obj) -> None:
    print(probes.dumps(obj))


def _table(rows: list[dict]) -> str:
    if not rows:
        return "(empty)"
    keys = list(rows[0])
    w = {k: max(len(k), *(len(str(r.get(k, ""))) for r in rows)) for k in keys}
    head = "  ".join(k.ljust(w[k]) for k in keys)
    return "\n".join([head, *("  ".join(str(r.get(k, "")).ljust(w[k]) for k in keys) for r in rows)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tanukura-tensor")
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status"); s.add_argument("--json", action="store_true"); s.add_argument("--no-ssh", action="store_true")
    sub.add_parser("serve-status")
    sub.add_parser("targets")
    k = sub.add_parser("catalog"); k.add_argument("--refresh", action="store_true"); k.add_argument("--json", action="store_true")
    pf = sub.add_parser("preflight"); pf.add_argument("target"); pf.add_argument("model")
    for name in ("swap", "load"):
        x = sub.add_parser(name); x.add_argument("target"); x.add_argument("model")
        x.add_argument("--execute", action="store_true"); x.add_argument("--confirm-stop", default="")
        x.add_argument("--no-force-tp", action="store_true"); x.add_argument("--context-length", type=int, default=32768)
    u = sub.add_parser("unload"); u.add_argument("target"); u.add_argument("--execute", action="store_true")
    u.add_argument("--confirm-stop", default="")
    r = sub.add_parser("route"); r.add_argument("--task", required=True); r.add_argument("--repo")
    c = sub.add_parser("compile"); c.add_argument("--task", required=True); c.add_argument("--repo", required=True)
    c.add_argument("--execute", action="store_true")
    i = sub.add_parser("index"); i.add_argument("--repo", required=True); i.add_argument("--execute", action="store_true")
    b = sub.add_parser("bench"); b.add_argument("--repo", default="."); b.add_argument("--execute", action="store_true")
    b.add_argument("--concurrency", type=int, default=4); b.add_argument("--sizes", type=int, nargs="+", default=list(bench.SIZES))
    b.add_argument("--write-threshold", action="store_true")
    sub.add_parser("serve-bridge")
    sub.add_parser("serve-mcp")
    sv = sub.add_parser("services", help="start/stop the status monitor and bridge, hidden")
    sv.add_argument("action", choices=["ensure", "start", "stop", "restart", "status", "unit"])
    sv.add_argument("unit_action", nargs="?", choices=list(services.UNIT_ACTIONS), default="status",
                    help="for `services unit`: start, stop or status (default: status)")
    sv.add_argument("--status-only", action="store_true")
    sv.add_argument("--persistent", action="store_true", help="no idle shutdown: run until `services stop` or logoff")
    sv.add_argument("--heal", action="store_true", help="reclaim stale/orphaned Tanukura service PIDs automatically")
    sv.add_argument("--target", help="for `services unit`: a [targets.<name>] key in tensor.toml")
    sv.add_argument("--unit", default="easel-comfyui.service",
                    help="for `services unit`: a unit from the registry, never the engine")
    e = sub.add_parser("eval"); e.add_argument("--tasks", default="eval/tasks.toml"); e.add_argument("--execute", action="store_true")
    e.add_argument("--modes", nargs="+", default=list(evalh.MODES), choices=evalh.MODES); e.add_argument("--write-threshold", action="store_true")
    a = ap.parse_args(argv)
    st = load_settings(a.config)
    leases = monitor.leases_for(st)

    if a.cmd == "status":
        snap = monitor.snapshot(st, with_ssh=not a.no_ssh)
        print(json.dumps(snap, default=str, indent=2) if a.json else monitor.render_text(snap))
        return 0
    if a.cmd == "serve-status":
        srv, _ = monitor.make_status_server(st)
        services.drain_on_terminate(srv)
        print(f"status on http://{st.status.host}:{st.status.port}/status", file=sys.stderr)
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
        return 0
    if a.cmd == "targets":
        _p({"targets": {k: v.model_dump() for k, v in st.targets.items()},
            "engines": {k: v.model_dump() for k, v in st.engines.items()},
            "models": {k: v.model_dump() for k, v in catalog.all_models(st).items()}})
        return 0
    if a.cmd == "catalog":
        cat = catalog.load(st)
        if a.refresh or cat is None:
            cat = catalog.build(st)
            print(f"# scanned; saved {catalog.save(st, cat)}", file=sys.stderr)
        print(json.dumps(cat, indent=2) if a.json else _table(catalog.rows(st, cat)))
        if cat.get("errors"):
            print(f"# scan errors: {cat['errors']}", file=sys.stderr)
        return 0
    if a.cmd == "preflight":
        _p(asdict(targets.preflight(st, a.target, a.model, leases, models=catalog.all_models(st), swap=True)))
        return 0
    if a.cmd in ("swap", "load"):
        prep = control.prepare_swap(st, a.target, a.model, force_tp=not a.no_force_tp, context_length=a.context_length)
        for n in prep["notes"]:
            print(f"# {n}")
        print(probes.dumps({"preflight": prep["preflight"], "deployments": prep["deployments"],
                            "deployment_source": prep["deployment_source"]}))
        print(prep["plan"].render())
        if not a.execute:
            print(f"# dry-run. To run it for real:\n{prep['approve_command']}")
            return 0
        try:
            for line in control.run_swap(st, prep, execute=True, confirm_stop=a.confirm_stop):
                print(line)
        except PermissionError as exc:
            print(f"refusing: {exc}", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "unload":
        deps, _src = control.current_deployments(st)
        plan = backends.plan_unload(st, a.target, deployments=deps)
        print(plan.render())
        if not a.execute:
            print(f"# dry-run. To run it: tanukura-tensor unload {a.target} --execute --confirm-stop {a.target}")
            return 0
        if a.confirm_stop != a.target or not plan.steps:
            print(f"refusing: pass --confirm-stop {a.target}" if plan.steps else "nothing to unload", file=sys.stderr)
            return 2
        for line in targets.execute(st, plan, leases):
            print(line)
        backends.record_after(st, plan, catalog.all_models(st))
        return 0
    if a.cmd == "route":
        files = compiler.collect_files(Path(a.repo)) if a.repo else {}
        rt = pipeline.decide(a.task, compiler.estimate_tokens(a.task), pipeline.mentioned_files(a.task, files),
                             st.router, st.base_dir, repo_tokens=sum(map(len, files.values())) // 4,
                             cluster_ok=pipeline.cluster_available(st))
        _p(asdict(rt))
        return 0
    if a.cmd == "compile":
        repo = Path(a.repo)
        rp = compiler.prepare(repo, st.compiler)
        _p({"files": len(rp.files), "chunks": len(rp.chunks), "prefix_tokens": compiler.estimate_tokens(rp.prefix),
            "chunk_tokens": [compiler.estimate_tokens(c.text) for c in rp.chunks],
            "concurrency": st.compiler.concurrency, "structured_output": st.compiler.structured_output})
        if not a.execute:
            print("# dry-run: no GB10 node requests sent. Re-run with --execute.")
            return 0

        async def go():
            cl = ChatClient(pipeline.cluster_api(st), timeout=st.compiler.timeout_s)
            try:
                return await compiler.compile_repo(repo, a.task, cl, st.compiler)
            finally:
                await cl.aclose()
        rep = asyncio.run(go())
        activity.record(st, "compile", repo=repo.name, chunks=len(rp.chunks), degraded=rep.degraded, errors=len(rep.errors),
                        status="degraded" if rep.degraded or rep.errors else "ok")
        _p({"degraded": rep.degraded, "errors": rep.errors, "pack": rep.pack.model_dump()})
        print(rep.context)
        return 0
    if a.cmd == "index":
        cache = IndexCache(st.path(st.index.path), st.index.max_rows)
        stale = cache.stale(compiler.collect_files(Path(a.repo)))
        _p({"cached": cache.count(), "stale": len(stale), "sample": stale[:20]})
        if a.execute:
            async def go():
                cl = ChatClient(pipeline.cluster_api(st), timeout=st.compiler.timeout_s)
                try:
                    return await pipeline.summarize_stale(Path(a.repo), cache, cl, st.compiler.model,
                                                          st.compiler.concurrency, params=st.index.request_params)
                finally:
                    await cl.aclose()
            done = asyncio.run(go())
            print(f"summarized {done} of {len(stale)} files; cache now {cache.count()}")
        return 0
    if a.cmd == "bench":
        api = pipeline.cluster_api(st)
        print(f"bench {st.compiler.model} on {api}: sizes {a.sizes}, then {min(4, a.concurrency)} in parallel")
        if not a.execute:
            print("# dry-run. --execute sends the requests to the GB10 nodes.")
            return 0
        res = asyncio.run(bench.run(st, api, Path(a.repo), sizes=a.sizes, concurrency=a.concurrency))
        rec = bench.recommend(res)
        out = {"single": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in res["single"]],
               "parallel_aggregate_decode_tok_s": res["parallel"]["aggregate_decode_tok_s"], "recommendation": rec}
        _p(out)
        if a.write_threshold:
            print(f"# wrote {bench.write(st, res, rec)} and {st.router.threshold_file}")
        return 0
    if a.cmd == "serve-bridge":
        from tanukura_tensor.bridge_openai import make_bridge
        srv = make_bridge(st)
        services.drain_on_terminate(srv, st.services.drain_s)
        print(f"bridge on http://{st.bridge.host}:{st.bridge.port}/v1 model={st.bridge.model_id}", file=sys.stderr)
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
        return 0
    if a.cmd == "services":
        if a.action == "unit":
            if not a.target:
                print("services unit needs --target <name> (a [targets.<name>] key in tensor.toml)",
                      file=sys.stderr)
                return 2
            _p(services.unit(st, a.target, a.unit, action=a.unit_action))
            return 0
        if a.action == "ensure":
            _p(services.ensure(st, persistent=a.persistent, heal=a.heal))
            return 0
        if a.action in ("stop", "restart"):
            _p(services.stop(st, heal_orphans=a.heal))
        if a.action in ("start", "restart"):
            _p(services.start(st, status_only=a.status_only, persistent=a.persistent))
        if a.action == "status":
            _p(services.status(st))
        return 0
    if a.cmd == "serve-mcp":
        from tanukura_tensor.bridge_mcp import serve
        serve(st)
        return 0
    if a.cmd == "eval":
        tasks = evalh.load_tasks(st.path(a.tasks))
        print(f"{len(tasks)} tasks x {a.modes}")
        if not a.execute:
            for t in tasks:
                print(f"  {t.id}: {t.check.get('kind')} on {t.repo}")
            print("# dry-run. --execute runs them (sends requests to the GB10 nodes for pack-local/cluster-only).")
            return 0

        async def go():
            sp, lo = ChatClient(pipeline.cluster_api(st)), ChatClient(st.local.lmstudio_url)
            try:
                return await evalh.run_all(st, tasks, a.modes, node=sp, local=lo)
            finally:
                await sp.aclose(); await lo.aclose()
        res = asyncio.run(go())
        print(evalh.write_results(st, res, write_threshold=a.write_threshold))
        _p(evalh.summarize(res))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
