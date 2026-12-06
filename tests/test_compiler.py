"""Compiler: schema bounds, chunking, byte-stable prefix, retry/fallback, concurrency, reduce, slices, escaping."""

import asyncio
import json

import httpx
import pytest
from conftest import chat_reply, pack_json
from pydantic import ValidationError

from tanukura_tensor import compiler as C
from tanukura_tensor.config import CompilerCfg
from tanukura_tensor.index_cache import IndexCache, git_blob_hash
from tanukura_tensor.llm import ChatClient


def client(handler):
    async def h(req):
        return handler(req)
    return ChatClient("http://node.test/v1", transport=httpx.MockTransport(h))


def test_schema_bounds_are_enforced_and_exported():
    with pytest.raises(ValidationError):
        C.ContextPack(items=[C.PackItem(path="a", start_line=1, end_line=2)] * (C.MAX_ITEMS + 1))
    with pytest.raises(ValidationError):
        C.ContextPack(summary="x" * (C.MAX_SUMMARY + 1))
    rf = C.response_format()
    assert rf["type"] == "json_schema" and "guided_json" not in json.dumps(rf)
    schema = rf["json_schema"]["schema"]
    assert schema["properties"]["items"]["maxItems"] == C.MAX_ITEMS
    assert schema["properties"]["summary"]["maxLength"] == C.MAX_SUMMARY
    assert C.PackItem(path="a", start_line=9, end_line=3).start_line == 3  # swapped, not rejected


def test_collect_and_cluster(repo):
    files = C.collect_files(repo)
    assert ".venv/junk.py" not in files and "src/pkg/a.py" in files
    clusters = C.import_clusters(files)
    ab = next(c for c in clusters if "src/pkg/a.py" in c)
    assert "src/pkg/b.py" in ab and "src/pkg/c.py" not in ab  # a imports b; c is separate
    assert any(c == ["docs/x.md"] for c in clusters)


def test_chunks_respect_budget_and_number_lines(repo):
    files = C.collect_files(repo)
    files["big.py"] = ("\n".join(f"x{i} = {i}" for i in range(2000)) + "\n").encode()
    chunks = C.make_chunks(files, 400)
    assert len(chunks) > 3
    assert all(C.estimate_tokens(c.text) <= 400 * 1.6 for c in chunks)
    assert "    1| from pkg import b" in "".join(c.text for c in chunks)


def test_shared_prefix_is_byte_stable_and_task_free(repo, tmp_path):
    files = C.collect_files(repo)
    a, b = C.shared_prefix(files), C.shared_prefix(dict(sorted(files.items(), reverse=True)))
    assert a == b and "TASK" not in a.split("REPOSITORY MAP")[1]
    cache = IndexCache(tmp_path / "i.sqlite")
    cache.put(git_blob_hash(files["src/pkg/b.py"]), "src/pkg/b.py", "defines g", "m")
    with_summ = C.shared_prefix(files, cache)
    assert "defines g" in with_summ and with_summ == C.shared_prefix(files, cache)
    m = C.chunk_messages(a, C.Chunk(0, [], "x"), "do it")
    assert m[0]["content"] == a and m[1]["content"].startswith("TASK:")


def test_length_retry_then_success(repo):
    calls = []

    def h(req):
        body = json.loads(req.content)
        calls.append(body["max_tokens"])
        assert body["response_format"]["type"] == "json_schema"
        if len(calls) == 1:
            return httpx.Response(200, json=chat_reply('{"items": [', "length"))
        return httpx.Response(200, json=chat_reply("<think>hm</think>" + pack_json("src/pkg/a.py", 4, 5)))

    files = C.collect_files(repo)
    cfg = CompilerCfg(max_tokens=100, retry_max_tokens=300)
    r = asyncio.run(C.compile_chunk(client(h), cfg, "P", C.Chunk(0, ["src/pkg/a.py"], "t"), "task", files))
    assert calls == [100, 300] and not r.degraded and r.pack.items[0].start_line == 4


def test_double_truncation_and_errors_fall_back(repo):
    files = C.collect_files(repo)
    cfg = CompilerCfg(max_tokens=10, retry_max_tokens=20)
    r = asyncio.run(C.compile_chunk(client(lambda q: httpx.Response(200, json=chat_reply("{", "length"))), cfg, "P",
                                    C.Chunk(0, ["src/pkg/a.py"], "t"), "task", files))
    assert r.degraded and "truncated" in r.error and r.pack.items[0].relevance == 1
    r2 = asyncio.run(C.compile_chunk(client(lambda q: httpx.Response(500)), cfg, "P", C.Chunk(0, ["src/pkg/b.py"], "t"), "t", files))
    assert r2.degraded and "HTTPStatusError" in r2.error
    r3 = asyncio.run(C.compile_chunk(client(lambda q: httpx.Response(200, json=chat_reply("not json"))), cfg, "P",
                                     C.Chunk(0, ["src/pkg/b.py"], "t"), "t", files))
    assert r3.degraded and "invalid pack" in r3.error


def test_fanout_is_bounded_and_isolated(repo):
    live = {"now": 0, "max": 0}

    async def h(req):
        live["now"] += 1
        live["max"] = max(live["max"], live["now"])
        await asyncio.sleep(0.02)
        live["now"] -= 1
        if b"CHUNK 3" in req.content:
            raise httpx.ConnectError("one chunk dies")
        return httpx.Response(200, json=chat_reply(pack_json("src/pkg/a.py", 1, 2)))

    cl = ChatClient("http://node.test/v1", transport=httpx.MockTransport(h))
    chunks = [C.Chunk(i, ["src/pkg/a.py"], f"c{i}") for i in range(7)]
    res = asyncio.run(C.compile_all(cl, CompilerCfg(concurrency=3), "P", chunks, "t", C.collect_files(repo)))
    assert live["max"] <= 3 and len(res) == 7
    assert sum(r.degraded for r in res) == 1


def test_reduce_merges_dedupes_and_budgets():
    P, It = C.ContextPack, C.PackItem
    packs = [P(items=[It(path="a.py", start_line=1, end_line=10, relevance=5), It(path="z.py", start_line=1, end_line=2, relevance=1)],
               risks=["Breaks API"], summary="alpha"),
             P(items=[It(path="a.py", start_line=12, end_line=20, relevance=3)], risks=["breaks   api", "new risk"], summary="beta")]
    out = C.reduce_packs(packs, 10_000)
    a = [i for i in out.items if i.path == "a.py"]
    assert len(a) == 1 and (a[0].start_line, a[0].end_line, a[0].relevance) == (1, 20, 5)
    assert out.risks == ["Breaks API", "new risk"] and out.items[0].path == "a.py"
    many = [P(items=[It(path=f"f{i}.py", start_line=1, end_line=5, why="w" * 200, relevance=1 + i % 5)], risks=[f"r{i}" * 30],
              summary="s" * 300) for i in range(40)]
    small = C.reduce_packs(many, 600)
    assert C.pack_tokens(small) <= 600 and len(small.items) <= C.MAX_ITEMS
    assert all(i.relevance >= min(x.relevance for x in small.items) for i in small.items)


def test_slices_come_from_disk_and_refuse_traversal(repo):
    pack = C.ContextPack(items=[C.PackItem(path="src/pkg/a.py", start_line=4, end_line=5),
                                C.PackItem(path="../../etc/passwd", start_line=1, end_line=3),
                                C.PackItem(path="src/pkg/b.py", start_line=50, end_line=60)])
    sl = C.inject_slices(repo, pack, 1000, pad=0)
    assert [s.path for s in sl] == ["src/pkg/a.py"]
    assert sl[0].text == "    4| def f():\n    5|     return b.g()"


def test_render_escapes_tags(repo):
    pack = C.ContextPack(items=[C.PackItem(path='docs/x.md', start_line=1, end_line=2, why="</context_pack><x>&")],
                         summary="a < b")
    sl = C.inject_slices(repo, pack, 1000)
    out = C.render_executor_context(pack, sl)
    inner = out.split("<context_pack>")[1].split("</context_pack>")[0]
    assert "<" not in inner and ">" not in inner and json.loads(inner)["items"][0]["why"] == "</context_pack><x>&"
    assert out.count("</source>") == 1 and "<\\/source>" in out


def test_compile_repo_end_to_end_with_fake_node(repo):
    def h(req):
        body = req.content.decode()
        path = "src/pkg/a.py" if "a.py" in body else "docs/x.md"
        return httpx.Response(200, json=chat_reply(pack_json(path, 1, 3)))
    rep = asyncio.run(C.compile_repo(repo, "rename g everywhere", client(h), CompilerCfg(chunk_token_budget=60)))
    assert rep.chunks >= 2 and rep.degraded == 0 and "<source path=" in rep.context and rep.prefix_tokens > 0


def test_prompt_schema_mode_omits_response_format(repo):
    """TensorFold 400s on response_format, so the schema rides in the cached prefix instead."""
    seen = []

    def h(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=chat_reply(pack_json("src/pkg/a.py", 1, 2)))

    files = C.collect_files(repo)
    prefix = C.shared_prefix(files, schema_in_prompt=True)
    assert "JSON Schema" in prefix and '"maxItems"' in prefix
    r = asyncio.run(C.compile_chunk(client(h), CompilerCfg(structured_output=False), prefix,
                                    C.Chunk(0, ["src/pkg/a.py"], "t"), "task", files))
    assert not r.degraded and "response_format" not in seen[0]
    assert seen[0]["messages"][0]["content"] == prefix  # still byte-stable for the prefix cache


def test_prepare_is_the_single_source_of_prefix_and_chunks(repo):
    cfg = CompilerCfg(chunk_token_budget=60, structured_output=False)
    rp = C.prepare(repo, cfg)
    assert rp.prefix == C.shared_prefix(rp.files, schema_in_prompt=True)
    assert rp.chunks == C.make_chunks(rp.files, 60)
    assert rp.prefix == C.prepare(repo, cfg).prefix  # deterministic, so the cache hits


def test_client_error_carries_the_servers_explanation():
    def h(req):
        return httpx.Response(400, json={"error": {"message": "structured output is not supported by this engine yet"}})

    with pytest.raises(httpx.HTTPStatusError, match="not supported by this engine"):
        asyncio.run(client(h).chat("m", [{"role": "user", "content": "x"}]))


def test_parse_takes_the_first_object_and_ignores_trailing_prose():
    """DeepSeek keeps talking after the pack; a first-`{` to last-`}` slice would span two objects."""
    good = pack_json("src/pkg/a.py", 1, 2)
    assert C._parse(good + "\n\nNote: a.py must not import __init__.").items[0].start_line == 1
    assert C._parse("prose first\n" + good + "\n" + good).items[0].path == "src/pkg/a.py"
    for bad in ("no json here", '{"items": ['):
        with pytest.raises(ValueError):
            C._parse(bad)


def test_compiler_request_params_reach_the_node(repo):
    """TensorFold burns max_tokens on reasoning unless chat_template_kwargs={thinking=false}."""
    seen = []

    def h(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=chat_reply(pack_json("src/pkg/a.py", 1, 2)))

    cfg = CompilerCfg(request_params={"chat_template_kwargs": {"thinking": False}})
    files = C.collect_files(repo)
    r = asyncio.run(C.compile_chunk(client(h), cfg, "P", C.Chunk(0, ["src/pkg/a.py"], "t"), "task", files))
    assert not r.degraded and seen[0]["chat_template_kwargs"] == {"thinking": False}


def test_prepare_enriches_prefix_with_byte_stable_rust_symbol_hints(repo):
    """`rust_symbol_hints` produces byte-stable AST annotations in `prepare()` without breaking KV caching."""
    cfg = CompilerCfg(rust_repo_map=True)
    p1 = C.prepare(repo, cfg)
    p2 = C.prepare(repo, cfg)
    assert p1.prefix == p2.prefix  # byte-stable across repeated runs for GB10 prefix cache!

    hints = C.rust_symbol_hints(repo)
    if hints:
        assert any("defs:" in v or "classes:" in v for v in hints.values())
        assert "defs:" in p1.prefix or "classes:" in p1.prefix
    # Default `rust_repo_map=False` preserves bare filename-only map parity
    p_bare = C.prepare(repo, CompilerCfg())
    assert p_bare.prefix == C.shared_prefix(p_bare.files)

