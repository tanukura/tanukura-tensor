"""Benchmark math against a fake streaming engine, and the threshold rule."""

import asyncio
import json

import httpx

from tanukura_tensor import bench


def sse_engine(prompt_tokens=8000, completion=50):
    def handler(req):
        body = json.loads(req.content)
        assert body["stream"] and body["max_tokens"] and body["messages"][0]["content"].startswith("[")
        chunks = [{"choices": [{"delta": {"content": "x"}}]} for _ in range(completion)]
        chunks.append({"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                                                "prompt_tokens_details": {"cached_tokens": 0}}})
        text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
    return httpx.MockTransport(handler)


def test_filler_is_real_source_of_the_requested_size(repo):
    text = bench.filler(repo, 100)
    assert len(text) == 400 and "def " in text


def test_run_and_recommend(settings, repo):
    res = asyncio.run(bench.run(settings, "http://node/v1", repo, sizes=(2000, 32000), concurrency=9,
                                transport=sse_engine()))
    assert len(res["single"]) == 2 and res["parallel"]["n"] == 4  # fan-out capped at 4
    r = res["single"][0]
    assert r["prompt_tokens"] == 8000 and r["completion_tokens"] == 50 and r["prefill_tok_s"] > 0
    rec = bench.recommend({"single": [{"prompt_tokens": 31000, "prefill_tok_s": 1450.0},
                                      {"prompt_tokens": 2000, "prefill_tok_s": 900.0}]})
    assert rec["threshold_tokens"] == 14000 and rec["ref_prompt_tokens"] == 31000
    assert bench.recommend({"single": [{"prompt_tokens": 32000, "prefill_tok_s": 9000.0}]})["threshold_tokens"] == 24000
    assert bench.recommend({"single": [{"prompt_tokens": 32000, "prefill_tok_s": 100.0}]})["threshold_tokens"] == 8000
    f = bench.write(settings, res, rec)
    (settings.base_dir / "eval" / "results").exists()
    assert json.loads(settings.path(settings.router.threshold_file).read_text())["threshold_tokens"] == 14000 and f.exists()
