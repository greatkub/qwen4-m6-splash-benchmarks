# Qwen4-35B-A3B on a 32 GB Mac mini M6

Local inference benchmark of Splash 1.8.0 on December 10, 2026. The six completed AIPerf runs cover SPEED-Bench Coding and RAG at concurrency 1, 2, and 4.

On Coding at concurrency 1, decode averaged **133.4 tokens/s per request**, Splash prefilled at **1,206 tokens/s**, and median time to first streamed token (TTFT) was **250 ms**. The median first answer token arrived at **5.98 s**. At concurrency 4 the batch finished about 49 minutes sooner, and p95 TTFT rose to **161.32 s**.

## Results

| Workload | Concurrent | Requests | Elapsed | Server prefill tok/s | Mean decode tok/s per request | Total output tok/s | TTFT p50 | TTFT p95 | First answer token p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Coding | 1 | 89 | 1h 58m 49s | 1,206 | 133.4 | 121.8 | 250 ms | 881 ms | 5.98 s |
| Coding | 2 | 89 | 1h 28m 34s | 1,112 | 94.0 | 159.4 | 290 ms | 2.06 s | 9.67 s |
| Coding | 4 | 89 | 1h 10m 08s | 1,211 | 64.4 | 188.5 | 749 ms | 161.32 s | 24.14 s |
| RAG | 1 | 105 | 17m 14s | 1,487 | 120.3 | 106.0 | 531 ms | 2.05 s | 2.10 s |
| RAG | 2 | 105 | 11m 11s | 1,568 | 84.3 | 144.1 | 530 ms | 2.52 s | 2.93 s |
| RAG | 4 | 105 | 10m 19s | 1,527 | 62.7 | 172.6 | 703 ms | 6.89 s | 4.39 s |

All **582 requests** completed with zero request errors. Each subset contains 80 conversations. Follow-up turns yielded 89 Coding requests and 105 RAG requests per run. The test used one run per setting, streaming Chat Completions and each request's natural completion length within the server limits. Concurrency caps the number of requests in flight.

Coding read about 0.8% of input tokens from the prompt cache, versus about 35% for RAG. At concurrency 1, Coding averaged 9,757 completion tokens per request, including 8,774 reasoning tokens. RAG averaged 1,046 completion tokens, including 562 reasoning tokens. RAG prompts supplied their context directly. The test measures model serving and the workloads differ in output length and cache reuse.

### Why Coding p95 TTFT reached 161 seconds

Five of the 89 requests at concurrency 4 waited 216–331 seconds for the first streamed token. Their Splash timing breakdowns were dominated by `claim wait`, the time spent waiting for the engine to allocate memory. For the slowest request, AIPerf measured 330.92 s of TTFT and Splash logged 330.25 s of memory wait and 0.33 s of prefill for that prompt.

Another request started streaming after 216.48 s, with 216.18 s in memory wait and 0.10 s in its own prefill. Its memory claim was granted in the same second that an earlier request finished generating 88,101 tokens, including 83,292 reasoning tokens. We matched the AIPerf records to the local Splash logs using server-reported token counts and completion timestamps. The per-request AIPerf timings are in the [Coding C4 export](runs/coding/c4).

Splash 1.8.0 documents this memory-admission behavior. A request can wait for memory while an earlier request remains active. The timings show when the requests waited and what Splash attributed the delays to. Testing whether the allocator held capacity longer than necessary would require another run under controlled settings. [Splash timing fields](https://github.com/incoai/splash/blob/1.8.0/docs/api.md#status) · [Splash memory under load](https://github.com/incoai/splash/blob/1.8.0/docs/performance.md#smaller-ggufs-on-24-gb-macs)

### Metric definitions

- **Server prefill tok/s** is the delta of Splash's `splash_prefill_input_tokens` counter divided by the delta of `splash_prefill_wall_milliseconds`, converted to seconds. This is a server-wide rate for time spent in prefill. AIPerf's separate client prefill estimate in the exports divides prompt length by TTFT and includes queueing and first-token overhead.
- **Mean decode tok/s per request** is the mean of AIPerf's `output_token_throughput_per_user`. It covers generation after the first streamed token and includes reasoning tokens.
- **Total output tok/s** is AIPerf's aggregate `output_token_throughput` over the full run.
- **TTFT** times the first streamed token, which can be reasoning. **First answer token** uses AIPerf's `time_to_first_output_token` to time the first non-reasoning answer token.
- **p50** is the median. **p95 TTFT** is the time within which about 95% of requests began streaming.

See the [AIPerf 0.14.0 metrics reference](https://docs.nvidia.com/aiperf/v0.14.0/reference/ai-perf-metrics-reference).

## Setup and reasoning

- **Machine:** Mac mini M6 with 32 GB unified memory.
- **Server:** [Splash 1.8.0](https://github.com/incoai/splash/releases/tag/1.8.0) with INT8 KV cache.
- **Checkpoint:** [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit).
- **Speculative drafter:** [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2).
- **Client:** NVIDIA AIPerf 0.14.0 against `http://127.0.0.1:8000`. DeepSeek Harness was tried separately for hands-on use.
- **Thinking:** Enabled at Qwen4's default **`high`**. The AIPerf commands omitted `reasoning_effort` and Splash used the Qwen4 chat template's default. Splash logged `effort absent · thinking on`. The model's effective default can be checked under `reasoning.default` in `GET /v1/models`. See the [Splash 1.8.0 reasoning settings](https://github.com/incoai/splash/blob/1.8.0/docs/server.md#default-reasoning-effort).
- **Prefix cache:** Coding C1 used the default cache namespace. Each of the other five runs used a distinct `cache_salt` for the whole run, allowing reuse within each run. The six runs are a comparison of the recorded settings, with this namespace difference at Coding C1.
- **Token accounting:** The original AIPerf runs used client tokenization with server usage collected alongside it. The Coding C1 export flagged a difference above 10% for 49 of 89 requests on at least one usage comparison. Both sets of measurements are available in the per-request export. The server prefill rate above uses Splash counters.

## Reproduce

Start Splash 1.8.0 with the model and launch options above. Set the concurrency limit to at least 4, leave the Qwen4 reasoning effort on Auto, and keep the endpoint listening on port 8000. Check the loaded model and effective reasoning setting:

```sh
curl -fsS http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

In a Python environment supported by AIPerf 0.14.0, install AIPerf and the Hugging Face CLI. Follow NVIDIA's [SPEED-Bench setup guide](https://docs.nvidia.com/aiperf/v0.14.0/tutorials/datasets-inputs/profile-with-speed-bench-dataset#one-time-setup) for gated source dataset access.

```sh
python3 -m pip install 'aiperf==0.14.0' huggingface-hub
hf auth login
```

Coding at concurrency 1, using the original cache policy:

```sh
aiperf profile \
  --public-dataset speed_bench_coding \
  --model mlx-community/Qwen4-35B-A3B-4bit \
  --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --concurrency 1 \
  --output-artifact-dir ./benchmark-reruns/coding-c1
```

RAG at concurrency 4, with one fresh cache namespace for the run:

```sh
aiperf profile \
  --public-dataset speed_bench_rag \
  --model mlx-community/Qwen4-35B-A3B-4bit \
  --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --concurrency 4 \
  --extra-inputs "cache_salt:$(uuidgen)" \
  --output-artifact-dir ./benchmark-reruns/rag-c4
```

Run the entire six-case matrix sequentially with a fresh output directory:

```sh
bash scripts/reproduce.sh
```

The commands above let AIPerf run one full pass over the selected conversations. They leave reasoning effort to Splash. The script preserves the original per-run cache policy and uses fresh salt values and portable artifact paths.

## Download and inspect the exports

[Download the full AIPerf export archive](<https://github.com/greatkub/qwen4-m6-splash-benchmarks/raw/refs/heads/main/qwen4-m6-splash-benchmarks.zip>) for all 582 completed requests and the separately marked 24-request pilot.

- [Summary CSV](summary.csv)
- Coding [C1](runs/coding/c1), [C2](runs/coding/c2), [C4](runs/coding/c4)
- RAG [C1](runs/rag/c1), [C2](runs/rag/c2), [C4](runs/rag/c4)
- [Throughput 1K pilot](runs/throughput_1k/c1), stopped after 24 completed requests. This partial run is outside the six completed cases and the results table.

Each run folder contains AIPerf's aggregate JSON, CSV and console table, plus Splash server metrics in JSON and CSV. The downloadable ZIP includes these files and the complete gzip-compressed per-request JSONL with chunk timing for each run. Machine-specific export paths were replaced with portable paths. The sharing copy contains measurements and excludes prompt input dumps and terminal logs. Use the official [SPEED-Bench dataset](https://huggingface.co/datasets/nvidia/SPEED-Bench) to obtain the inputs.

To regenerate the summary from the repository, run `python3 scripts/summarize.py`. To inspect per-request data, extract the ZIP and run the following from the extracted folder:

```sh
python3 scripts/summarize.py
gzip -dc runs/coding/c1/profile_export.jsonl.gz
```
