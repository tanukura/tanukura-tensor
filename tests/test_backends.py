"""Backends: deployment discovery, swap/unload plans per engine, and the run_swap safety gates.

Nothing here reaches a GB10 node: plans are inspected as text and executed only with fake runners.
"""

import pytest

from tanukura_tensor import backends, control
from tanukura_tensor.targets import Preflight

TF = {"node-tp2": {"engine": "tensorfold", "model": "exl3", "nodes": ["node-a", "node-b"], "served_name": "D"}}


def test_discover_tensorfold_pair_and_labelled_vllm(settings):
    both = {"node-a": [{"name": "tf-head", "image": "i", "labels": {}}],
            "node-b": [{"name": "tf-lanes", "image": "i", "labels": {}}]}
    assert backends.discover(settings, both) == TF
    half = {"node-a": [{"name": "tf-head", "image": "i", "labels": {}}], "node-b": []}
    assert backends.discover(settings, half) == {}  # one half of TP2 is not a deployment
    assert backends.discover(settings, {"node-a": None, "node-b": []}) is None  # unknown stays unknown
    lab = {"tanukura.target": "node-b", "tanukura.model": "oss", "tanukura.engine": "vllm", "tanukura.served": "gpt-oss-120b"}
    got = backends.discover(settings, {"node-a": [], "node-b": [{"name": "tanukura-vllm", "image": "v", "labels": lab}]})
    assert got == {"node-b": {"engine": "vllm", "model": "oss", "nodes": ["node-b"], "served_name": "gpt-oss-120b"}}


def test_swap_tensorfold_pair_to_single_vllm(settings):
    plan = backends.plan_swap(settings, "node-b", "oss", models=settings.models, deployments=TF)
    assert plan.stops == ["node-tp2"] and plan.leases == ["node-a", "node-b"]
    cmds = [s.command for s in plan.steps]
    head_ssh = settings.targets["node-a"].ssh
    assert plan.steps[0].where == head_ssh and cmds[0] == "export STOP_TIMEOUT=60; cd ~/tf && ./stop.sh"  # one step stops both ranks
    assert "docker stop" not in cmds[0] and "docker start" not in " ".join(cmds)
    run = cmds[1]
    for part in ("docker run -d --name tanukura-vllm --gpus all --network host", "--label=tanukura.target=node-b",
                 "--label=tanukura.model=oss", '-v "$HOME/models:/models:ro"', "nvcr.io/nvidia/vllm:test",
                 "vllm serve /models/gpt-oss-120b --served-model-name gpt-oss-120b", "--host 0.0.0.0",
                 f"--port {settings.targets['node-b'].port}", "--enable-prefix-caching"):
        assert part in run, part
    assert "--tensor-parallel-size" not in run and "NCCL" not in run
    assert plan.steps[-1].where == "wait" and plan.steps[-1].wait["model"] == "gpt-oss-120b"
    roll = [s.command for s in plan.rollback]
    assert roll[0].startswith("docker stop -t 60 tanukura-vllm")  # free node-b first...
    assert len(roll) == 2 and "./start.sh" in roll[1] and plan.rollback[1].where == head_ssh  # ...then the launcher
    assert "docker start" not in " ".join(roll)  # the TF containers are --rm: nothing to `docker start`
    text = plan.render()
    assert "STOPS running: node-tp2" in text and "rollback" in text and "dry-run" in text


def test_vllm_tp2_plan_worker_first(settings):
    plan = backends.plan_swap(settings, "node-tp2", "oss", models=settings.models, deployments={})
    worker, head, wait = plan.steps
    for s in (worker, head):
        for flag in ("--tensor-parallel-size 2", "--nnodes 2", "--distributed-executor-backend mp",
                     "--master-addr 10.0.0.1", "--master-port 25000", "-e=NCCL_SOCKET_IFNAME=rdma0", "--max-num-seqs 6"):
            assert flag in s.command, flag
    assert "--node-rank 1" in worker.command and "--headless" in worker.command and "--port" not in worker.command
    assert "--node-rank 0" in head.command and "--port" in head.command and wait.where == "wait"
    assert plan.stops == [] and plan.rollback == []


def test_swap_back_to_tensorfold_runs_the_launcher_on_the_head(settings):
    dep = {"node-a": {"engine": "vllm", "model": "coder", "nodes": ["node-a"], "served_name": "qwen3-coder"}}
    plan = backends.plan_swap(settings, "node-tp2", "exl3", models=settings.models, deployments=dep)
    cmds = [s.command for s in plan.steps]
    assert cmds[0].startswith("docker stop -t 60 tanukura-vllm && docker rm tanukura-vllm")
    start = plan.steps[1]
    assert start.where == settings.targets["node-a"].ssh and len(plan.steps) == 3  # stop, start.sh, wait
    assert 'cd ~/tf && ./start.sh > "$HOME/.cache/tanukura-tensor/tensorfold-start.log" 2>&1 < /dev/null' in start.command
    assert start.command.endswith("exit $rc") and start.timeout_s == settings.engines["tensorfold"].ready_timeout_s
    assert plan.stops == ["node-a"] and plan.steps[-1].wait["model"] == "D"


def test_tensorfold_without_a_launcher_is_refused(settings):
    settings.engines["tensorfold"].start_cmd = ""
    with pytest.raises(ValueError, match="start_cmd"):
        backends.plan_swap(settings, "node-tp2", "exl3", models=settings.models, deployments={})


def test_ssh_steps_use_their_own_timeout(settings, monkeypatch):
    from tanukura_tensor import probes, targets

    seen = {}
    monkeypatch.setattr(probes, "run_hidden", lambda argv, timeout, input_text=None: seen.update(t=timeout))
    targets._run_step(targets.Step("u@h", "true", "n", timeout_s=1800))
    assert seen["t"] == 1800


def test_lmstudio_swap_and_unload(settings):
    dep = {"local-gpu": {"engine": "lmstudio", "model": "qwen", "nodes": ["local-gpu"], "served_name": "old-model"}}
    plan = backends.plan_swap(settings, "local-gpu", "qwen", models=settings.models, deployments=dep, context_length=16384)
    assert plan.steps[0].argv == ["lms", "unload", "old-model"]
    assert plan.steps[1].argv[:3] == ["lms", "load", "Qwen3/Qwen3.5-9B-Q4_K_M.gguf"] and "16384" in plan.steps[1].argv
    un = backends.plan_unload(settings, "node-tp2", deployments=TF)
    assert [s.command for s in un.steps] == ["export STOP_TIMEOUT=60; cd ~/tf && ./stop.sh"]
    assert backends.plan_unload(settings, "node-a", deployments=TF).steps == []


def test_record_after_updates_deployments(settings):
    backends.save_deployments(settings, TF)
    plan = backends.plan_swap(settings, "node-b", "oss", models=settings.models, deployments=TF)
    deps = backends.record_after(settings, plan, settings.models)
    assert list(deps) == ["node-b"] and deps["node-b"]["engine"] == "vllm"
    assert backends.load_deployments(settings)["node-b"]["served_name"] == "gpt-oss-120b"


def _ok_preflight(settings, target, model, leases, **kw):
    return Preflight(target, model, True, True, [], [], engine="vllm")


def test_run_swap_gates(settings):
    prep = control.prepare_swap(settings, "node-b", "oss", deployments=TF, preflight_fn=_ok_preflight)
    assert prep["approve_command"] == "tanukura-tensor swap node-b oss --execute --confirm-stop node-tp2"
    ran = []
    runner = lambda s: (ran.append(s.note), (True, "ok"))[1]  # noqa: E731
    with pytest.raises(PermissionError, match="dry-run"):
        control.run_swap(settings, prep, execute=False, runner=runner)
    with pytest.raises(PermissionError, match="confirm-stop node-tp2"):
        control.run_swap(settings, prep, execute=True, runner=runner)
    assert ran == []  # nothing ran before every gate passed
    control.run_swap(settings, prep, execute=True, confirm_stop="node-tp2", runner=runner)
    assert len(ran) == len(prep["plan"].steps) and backends.load_deployments(settings)["node-b"]["model"] == "oss"


def test_run_swap_refuses_failed_preflight_and_forces_tp(settings):
    prep = control.prepare_swap(settings, "node-a", "ds", deployments={})
    assert prep["target"] == "node-tp2" and "forced node-tp2" in prep["notes"][0]
    with pytest.raises(PermissionError, match="preflight failed"):  # ssh is unavailable in tests -> fits unknown
        control.run_swap(settings, prep, execute=True, runner=lambda s: (True, ""))
    with pytest.raises(ValueError, match="unknown model"):
        control.prepare_swap(settings, "node-a", "nope", deployments={})


def test_auto_target_picks_local_a_holding_node_or_the_tp_group(settings):
    models = settings.models
    assert control.auto_target(settings, models["qwen"]) == "local-gpu"
    assert control.auto_target(settings, models["coder"]) == "node-a"
    assert control.auto_target(settings, models["oss"]) == "node-a"  # first node holding it
    assert control.auto_target(settings, models["exl3"]) == "node-tp2"
