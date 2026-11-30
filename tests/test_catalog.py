"""Catalog: scan parsing, engine compatibility, flag harvesting, merge into loadable models."""

import json

from tanukura_tensor import catalog

GB = 1024**3
SCAN = "\n".join([
    f"M|models|Qwen3-Coder-30B-A3B-FP8|{30 * GB}|fp8|Qwen3MoeForCausalLM|Apache License Version 2.0",
    f"M|models|gpt-oss-120b|{61 * GB}|mxfp4|GptOssForCausalLM|Apache License",
    f"M|hf|models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw|{197 * GB}|exl3|DeepseekV4|MIT License|snapshots/abc/",
    "M|hf|models--openai--gpt-oss-120b|40|?|?||",
    "C|vllm-qwen3-coder|nvcr.io/nvidia/vllm:26.10-py3|" + json.dumps(
        ["vllm", "serve", "/models/Qwen3-Coder-30B-A3B-FP8", "--served-model-name=qwen3-coder", "--host=0.0.0.0",
         "--port=8001", "--max-model-len=65536", "--tool-call-parser=qwen3_coder", "--api-key", "sk-secretsecret"]),
    "C|tf|tensorfold:x|" + json.dumps(["tf-dsv41-lanes", "/hf/x", "--token-map", "/m.json"]),
])


def test_parse_scan_and_harvest(settings):
    entries, flags = catalog.parse_scan("node-a", SCAN)
    by = {e["name"]: e for e in entries}
    ds = by["Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw"]
    assert ds["format"] == "exl3" and ds["container_path"].endswith("/snapshots/abc") and ds["license"] == "MIT"
    assert by["Qwen3-Coder-30B-A3B-FP8"]["license"] == "Apache-2.0"
    path, served, fl = "/models/Qwen3-Coder-30B-A3B-FP8", *flags["/models/Qwen3-Coder-30B-A3B-FP8"]
    assert served == "qwen3-coder" and "--max-model-len=65536" in fl and not any("8001" in f for f in fl)
    assert "sk-secretsecret" not in json.dumps(flags)  # secrets never reach the cache


def test_engine_rules(settings):
    settings.models["exl3"].path = "/hf/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/abc"
    entries, _ = catalog.parse_scan("node-a", SCAN)
    eng = {e["name"]: catalog.engines_for(e, settings) for e in entries}
    assert eng["Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw"] == {
        "tensorfold": "ok", "vllm": "vLLM cannot load EXL3", "lmstudio": "LM Studio loads GGUF (not safetensors) on the local host"}
    assert eng["gpt-oss-120b"]["vllm"] == "ok" and eng["gpt-oss-120b"]["tensorfold"] != "ok"
    assert all(v.startswith("stub") for v in eng["openai/gpt-oss-120b"].values())
    gguf = {"format": "gguf", "size_bytes": 5 * GB, "container_path": "a.gguf"}
    assert catalog.engines_for(gguf, settings)["lmstudio"] == "ok"


def test_build_merges_nodes_and_flags(settings, tmp_path):
    second = SCAN.replace("Qwen3-Coder-30B-A3B-FP8|", "X|").replace("C|vllm", "Cx|")  # node-b: only gpt-oss
    scans = {"node-a": SCAN, "node-b": second}
    settings.targets["node-a"].ssh, settings.targets["node-b"].ssh = "a", "b"
    host_of = {"a": "node-a", "b": "node-b"}
    gguf_dir = tmp_path / "lms" / "local"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "Qwen3.5-9B-Q4_K_M.gguf").write_bytes(b"x" * 10)
    (gguf_dir / "mmproj-x.gguf").write_bytes(b"x")
    settings.local.lmstudio_models_dir = str(tmp_path / "lms")
    cat = catalog.build(settings, ssh=lambda target, script, timeout: scans[host_of[target]])
    catalog.save(settings, cat)
    settings.models["oss"].nodes = []  # tensor.toml knows the model, the scan says where it is
    models = catalog.all_models(settings)
    oss = models["oss"]  # same path as the toml entry -> merged into it, not duplicated
    assert sorted(oss.nodes) == ["node-a", "node-b"] and oss.runtimes == ["vllm"] and oss.license == "Apache-2.0"
    coder = models["qwen3-coder-30b-a3b-fp8"]
    assert coder.served_name == "qwen3-coder" and coder.nodes == ["node-a"] and "--tool-call-parser=qwen3_coder" in coder.serve_flags
    assert "openai-gpt-oss-120b" not in models  # stubs are not loadable
    assert not any("mmproj" in k for k in models)
    rows = catalog.rows(settings, cat)
    assert any(r["can_load"] == "none" and "stub" in r["cannot"] for r in rows)


def test_license_and_redact():
    assert catalog.license_of("                                 Apache License\n Version 2.0") == "Apache-2.0"
    assert catalog.license_of("MIT License\n\nCopyright") == "MIT" and catalog.license_of("license: other") == "unknown"
    assert catalog._redact(["--api-key", "x", "--token=abc", "hf_abcdefghijk"]) == ["--api-key", "<redacted>", "--token=<redacted>", "<redacted>"]


def test_a_repo_dir_and_its_snapshot_are_one_checkpoint(settings):
    from tanukura_tensor import catalog

    settings.models["exl3"].path = "/hf/hub/models--Mia-AiLab--X-EXL3/snapshots/abc"
    entry = {"format": "exl3", "size_bytes": 197 * GB, "container_path": "/hf/hub/models--Mia-AiLab--X-EXL3"}
    assert catalog.engines_for(entry, settings)["tensorfold"] == "ok"
    assert catalog.checkpoint_id("/models/a/") == "/models/a"
