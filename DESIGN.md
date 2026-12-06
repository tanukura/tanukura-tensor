# tanukura-tensor — design (phase 1)

## TL;DR
- The GB10 nodes compile big or cross-file repo context into a bounded **ContextPack**. The pack holds file paths and line ranges, never prose-only. `prism-ml/bonsai-27b` (Ternary-Bonsai-2.5-27B, ternary 2-bit) on the local host then gets the **exact source slices read from disk** and does the interactive work.
- One CLI (`tanukura-tensor`) places models on `node-a`, `node-b`, `node-tp2` or `local-gpu`, behind leases and a memory preflight. Every load and unload is a dry-run unless you pass `--execute`.
- Code Puppy reaches it two ways, and Code Puppy itself is never modified: an OpenAI-compatible model `tanukura-tensor` on `127.0.0.1:8766`, and an MCP server (`tensor_status`, `tensor_plan_load`, `tensor_run`).
- The Bento drawer gets a `tensor` panel and remote-GB10 node GPU samples from a stdlib-only adapter. It polls one aggregated status endpoint on `127.0.0.1:8765`.
- The router defaults are conservative: 24k tokens, or 12k with a cross-file signal. The eval harness replaces them with measured numbers.

## What I changed vs concept.md / Improvements.md / Gemini
| Topic | Concept | Built |
|---|---|---|
| Structured output | `guided_json` | `response_format: json_schema` (strict) from the Pydantic model; TensorFold rejects that, so `structured_output = false` puts the same schema in the cached prefix |
| Bounds | descriptions only | `max_length` on lists/strings (Pydantic v2's `max_items`), enforced at parse and exported to the schema |
| Truncation | none | `finish_reason=="length"` → retry at `retry_max_tokens` → non-LLM fallback pack (marked `degraded`) |
| Fan-out | `gather` of all | `Semaphore(concurrency)` with a default of **4** (long prefills are admitted about one at a time on the MiaAI recipe) and `return_exceptions=True` |
| Merge | string concat | real reduce: per-path range merge, risk dedupe, relevance ranking, global token budget (2,500) |
| Executor input | 600-token summary | `<context_pack>` JSON plus **verbatim `<source>` slices from disk** with line numbers |
| XML | list repr in attributes | JSON-in-tag with `< > &` escaped as `\u003c`…; `</source` neutralised; attributes `html.escape`d |
| Chunking | by size | by **import-graph cluster** (union-find over local imports); non-Python files by folder; huge files split by line windows |
| Prefix cache | "keep it stable" | `shared_prefix()` = constant system prompt + sorted repo map (+ cached one-line summaries). No task, time, or ids, so the bytes are identical for the same repo state |
| Per-query cost | GB10 nodes on every query | SQLite **blob-hash index** (`index --execute` summarises only changed files); summaries feed the repo map |
| Router | guess 8–12k | 24k-token, or 12k with a cross-file signal (≥3 files named, or wording like "refactor/across/every caller"); `eval/results/threshold.json` overrides |
| TP=2 launch | single `vllm serve --tp 2` | multi-node `--nnodes 2 --node-rank N --master-addr/--master-port --distributed-executor-backend mp`, worker first (`--headless`), NCCL/GLOO env, LAN bind (not 0.0.0.0) |
| Serve knobs | seqs 32, batched 32768, util 0.90 | MiaAI-measured: seqs 6, batched 8192, util 0.835, `--long-prefill-token-threshold 1024`, `--kv-cache-dtype nvfp4_ds_mla`. These were measured on V4-Flash **0731**; re-check them on 1017 |
| Prefix metric | `gpu_prefix_cache_hit_rate` | rate computed from `prefix_cache_hits/queries` counters; TensorFold metric names are parsed too |
| "Zero contention" | claimed | the local host memory guard (commit headroom, free RAM, VRAM, vmmem and ComfyUI sizes) before any the local host load |

Timing: on 0731 TP=2, measured TTFT was 22.96 s at 32k and 78.75 s at 128k (about 1.4–1.7k prefill tok/s). The concept's "1–2 s for 80k" is not realistic for unique tokens, so the pack path only pays off for genuinely large or cross-file work. **1017 is unbenchmarked**; run the eval.

## Modules
`config` (tensor.toml) · `probes` (read-only HTTP/TCP/ssh, Prometheus parsing) · `local` (memory guard) · `targets` (registry, leases, preflight, plans, execute) · `compiler` · `index_cache` · `router` · `pipeline` (route→compile→execute) · `monitor` (+ `/status`) · `bridge_openai` · `bridge_mcp` · `drawer` · `evalh` · `cli`.
Runtime deps: `pydantic`, `httpx`. Everything else is stdlib.

## Safety model
- **Dry-run by default.** `load` and `unload` print the exact commands. `--execute` also requires that preflight passes: it fits, and the target is not busy.
- **Leases.** `state/leases/<target>.json` is created with `O_CREAT|O_EXCL`. `node-tp2` leases both members. A failed step releases the lease. Leases expire after a TTL (2 h).
- **Busy.** A target is busy if it has a foreign lease, **an existing listener on its API port** (the current :8888 job, or the MiaAI recipe's default 8888 bind), or running/waiting requests.
- **Fit.** Per node, the need is `size / nodes + KV + 6 GB OS`. GB10 nodes are checked over ssh (`free -b`; GB10 reports VRAM as N/A, so unified RAM is what counts). An unknown result fails closed.
- **the local host guard.** It fails when commit headroom after the load would drop below 12 GB, free RAM below 4 GB, or VRAM margin below 1.5 GB. It hints at ComfyUI `/free` and the WSL cap.
- MCP `tensor_plan_load` **never executes**. Real loads only happen from the CLI.
- Services bind 127.0.0.1 and start hidden (`tanukura-tensor services start`). No telemetry. No secrets in config (`api_key_env` names only).

## Data flow (cluster-pack route)
```
Code Puppy ──/v1/chat/completions──▶ bridge (127.0.0.1:8766)
   route(conv tokens, files named, cross-file wording, repo size, nodes healthy & not queued)
   └─ cluster-pack: collect → clusters → chunks → [GB10 node ×N, Semaphore 4, json_schema] → reduce → slices
      context memoised per conversation (follow-up/tool turns reuse it)
   └─ forward to LM Studio prism-ml/bonsai-27b with system=<context_pack>+<source…>; tools/stream pass through
```

- **Runtime match.** Each model lists `runtimes`. Preflight fails if the target's generator (vLLM for GB10 nodes, `lms` for the local host) can't load it. The live EXL3 checkpoint is TensorFold-only.

## Measured on this rig (2026-12-02, live 1017 + bonsai-27b)
Executor is `prism-ml/bonsai-27b` (`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`, 7.37 GB, Apache-2.0), 16384 context.

- **TensorFold rejects structured output.** `response_format` *and* the `guided_*` fields both answer
  `400 structured output ... is not supported by this engine yet`. `structured_output = false` moves the
  same Pydantic schema into the cached prefix (`schema_prompt()`), so it stays one source of truth.
- **Thinking must be switched off per engine.** A reasoning model spends `max_tokens` reasoning and
  returns empty `content`. On TensorFold, `chat_template_kwargs = { thinking = false }` gives 0 reasoning
  tokens; a bare `enable_thinking = false` is silently ignored. On LM Studio the equivalent is
  `reasoning_effort = "none"` — `chat_template_kwargs` is ignored there. Both live in
  `[compiler].request_params` / `[local].request_params`.
- **APC engages only above ~2048 tokens, in 2048-token blocks.** A 736-token repo map never caches
  (`cached_tokens = 0`); a 7352-token prefix cached 6144 and prefill fell 4.16 s → 1.02 s. The byte-stable
  prefix pays off on big repos and costs nothing on small ones.
- **Executor throughput.** bonsai-27b: 45.9 tok/s with effort off (135 tokens in 2.9 s). With thinking on,
  377 of a 400-token budget went to reasoning and `finish_reason` was `length` with empty `content`.
- **Compile cost.** 27 files → 4 chunks (20819/21244/23800/5689 tokens; 53720 prompt tokens), 68.5 s,
  `degraded: 0`, concurrency 4 — about 785 prefill tok/s, prefill-bound as the 0731 numbers predicted.
- **Router threshold** comes from `eval/threshold.json` at 17000 tokens.

## Phase 2 (not built, YAGNI until the eval says so)
- BM25 or embedding retrieval over the index, so not every chunk has to go to the GB10 nodes.
- The Qwen tokenizer for exact counts (`TokenCounter` is already pluggable).
- A TensorFold launch generator (the live pair runs TensorFold, not vLLM; see the report).
- Expert-parallel vs TP comparison on 1017.
