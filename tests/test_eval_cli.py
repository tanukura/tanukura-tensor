"""Eval harness with fakes, the shipped task file, and CLI dry-run guarantees."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from conftest import chat_reply, pack_json

from tanukura_tensor import cli, evalh, targets
from tanukura_tensor.llm import ChatClient

ROOT = Path(__file__).resolve().parents[1]


def fake(content):
    async def h(req):
        return httpx.Response(200, json=chat_reply(content(json.loads(req.content))))
    return ChatClient("http://x/v1", transport=httpx.MockTransport(h))


def test_shipped_task_file_parses():
    tasks = evalh.load_tasks(ROOT / "eval" / "tasks.toml")
    assert len(tasks) >= 5 and all(t.check["kind"] in ("regex", "command") for t in tasks)


def test_run_all_modes_and_threshold(settings, repo, tmp_path):
    task = evalh.EvalTask("t1", "what does g return? answer ANSWER=<n>", str(repo), {"kind": "regex", "pattern": r"ANSWER=1"})
    node = fake(lambda b: pack_json("src/pkg/b.py", 1, 2) if b.get("response_format") else "ANSWER=1")
    local = fake(lambda b: "ANSWER=1" if "<context_pack>" in json.dumps(b) else "ANSWER=0")
    res = asyncio.run(evalh.run_all(settings, [task], node=node, local=local))
    got = {r.mode: r.passed for r in res}
    assert got == {"direct-local": False, "pack-local": True, "cluster-only": True}
    th = evalh.recommend_threshold(res, 24000)
    assert th == res[0].tokens_in
    f = evalh.write_results(settings, res, write_threshold=True)
    assert f.exists() and json.loads(settings.path(settings.router.threshold_file).read_text())["threshold_tokens"] == th


def test_command_check():
    import sys
    t = evalh.EvalTask("c", "p", ".", {"kind": "command", "argv": [sys.executable, "-c", "import sys; sys.exit(0 if 'ok' in sys.stdin.read() else 1)"]})
    assert evalh.check(t, "ok") and not evalh.check(t, "no")


@pytest.fixture
def cfgfile(settings, tmp_path):
    t = settings.targets
    lines = [f'[targets.{k}]\nkind="{v.kind}"\napi="{v.api}"\nport={v.port}\nhost="{v.host}"\nmembers={json.dumps(v.members)}\nmem_total_gb=121\n'
             for k, v in t.items()]
    lines.append('[cluster]\nmaster_addr="10.0.0.1"\n')
    lines.append('[engines.vllm]\nkind="vllm"\nimage="vllm:test"\n')
    lines.append('[models.ds]\nserved_name="D"\npath="/m"\nsize_gb=197\nlicense="MIT"\n')
    p = tmp_path / "tensor.toml"
    p.write_text("\n".join(lines))
    return p


def test_cli_load_is_dry_run_by_default(cfgfile, monkeypatch, capsys):
    monkeypatch.setattr(targets, "execute", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not execute")))
    assert cli.main(["--config", str(cfgfile), "swap", "node-tp2", "ds"]) == 0
    out = capsys.readouterr().out
    assert "--nnodes 2" in out and "dry-run" in out and "tanukura-tensor swap node-tp2 ds --execute" in out


def test_cli_execute_refuses_when_preflight_fails(cfgfile, monkeypatch, capsys):
    monkeypatch.setattr(targets, "execute", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not execute")))
    assert cli.main(["--config", str(cfgfile), "load", "node-a", "ds", "--execute"]) == 2  # forced TP2; fit unknown
    assert "forced node-tp2" in capsys.readouterr().out


def test_cli_compile_and_eval_dry_run(cfgfile, repo, capsys):
    assert cli.main(["--config", str(cfgfile), "compile", "--task", "x", "--repo", str(repo)]) == 0
    assert "no GB10 node requests sent" in capsys.readouterr().out
    (cfgfile.parent / "eval").mkdir(exist_ok=True)
    (cfgfile.parent / "eval" / "tasks.toml").write_text((ROOT / "eval" / "tasks.toml").read_text())
    assert cli.main(["--config", str(cfgfile), "eval"]) == 0
    assert "dry-run" in capsys.readouterr().out


def test_cli_compile_execute_prints_the_pack(cfgfile, repo, capsys, monkeypatch):
    """--execute must reach compile_repo and print the pack; the dry-run tests miss this path."""
    def fake_client(*a, **k):
        reply = chat_reply(pack_json("src/pkg/a.py", 1, 3))
        return ChatClient("http://node.test/v1", transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply)))

    monkeypatch.setattr(cli, "ChatClient", fake_client)
    assert cli.main(["--config", str(cfgfile), "compile", "--task", "x", "--repo", str(repo), "--execute"]) == 0
    out = capsys.readouterr().out
    assert "<source path=" in out and '"degraded": 0' in out
