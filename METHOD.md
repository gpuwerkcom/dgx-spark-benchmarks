# Method

## Hardware and software

| | September runs | November run |
|---|---|---|
| Machines | One GB10 machine (Lenovo ThinkStation PGX), 128 GB LPDDR5x at 273 GB/s | Two GB10 machines, 128 GB each, linked by one ConnectX-7 cable (200 Gb/s ports) |
| OS | Not recorded in the log | DGX OS 7 image |
| Engine | vLLM 0.27.1 | vLLM 0.33.0 (pip), PyTorch 2.14.0+cu130, NVIDIA driver 580.159.03, FlashInfer |
| Server flags | `--gpu-memory-utilization 0.85`; `--max-model-len 262144` (30B-A3B) or `32768` (70B) | `--max-model-len 8192 --gpu-memory-utilization 0.85`; TP=2 with vLLM's multiprocessing backend (`--nnodes 2`), NCCL over RoCE |
| Nothing else on the GPU | Yes ("gpu holders before serve: []" in the log) | Yes |

## Workloads

All with `vllm bench serve`, `--dataset-name random`, against the local server
(127.0.0.1). The exact argument list of every invocation is printed in the raw
log above its result block.

| Section in the log | Input / output tokens | Requests | Concurrency |
|---|---|---|---|
| prefill | 8,192 / 1 | 16 | 1 |
| generate batch 1 | 128 / 512 | 8 | 1 |
| concurrency 8 to 256 | 512 / 256 | 3 × concurrency (24 to 768) | 8, 32, 64, 128, 256 |
| max context | 262,080 / 16 (30B-A3B) or 131,008 / 16 (70B) | 2 | 1 |
| TP=1 and TP=2 (November) | 1,024 / 256, `--ignore-eos --seed 1` | 8, 16, 64 | 1, 4, 16 |

The September runs did not pass `--ignore-eos`, so a request could end before
its output length; the November run did.

## Repeat it

```bash
vllm serve <weights> --gpu-memory-utilization 0.85 --max-model-len 32768
vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
  --model <weights> --dataset-name random \
  --random-input-len 128 --random-output-len 512 \
  --num-prompts 8 --max-concurrency 1
```

Change the input and output lengths, prompt count and concurrency per the table.

## Reading the numbers

- `output_tok_s` is generated tokens per second across all requests;
  `total_tok_s` adds the prompt tokens.
- Prefill speed is the prompt length divided by the median time to first
  token: 8,192 / 1.436 s ≈ 5,705 tok/s for the 30B-A3B model.
- Single-request decode is bounded by memory bandwidth divided by the bytes of
  weights read per token: 273 GB/s over about 37 GB for a 70B model at 4-bit
  caps it near 7.4 tok/s; the measured 6.0 is about 80% of that.

## 1 December 2026 chat runs

| | |
|---|---|
| Machines | One ASUS GX10 and one NVIDIA DGX Spark (GB10, 128 GB each), one model at a time; the machine is in every row |
| Engine | vLLM 0.34.1rc1 nightly, container image `vllm/vllm-openai@sha256:3f80650e4049…` (full digest in `run.sh`), NVIDIA driver 580.159.03 |
| Server flags | `--max-model-len 32768 --max-num-seqs 16 --no-enable-prefix-caching`, `--gpu-memory-utilization` 0.6 to 0.78; per-model flags are in each log's `docker run` line |
| Prompts | 12 fixed chat prompts (4 code, 4 prose, 2 JSON, 2 reasoning), each with a unique first line. At 16 concurrent, 32 requests per run |
| Requests | `max_tokens` 512, temperature 0, reasoning left at each model's default, streamed |
| Runs | Three at each of 1, 4 and 16 concurrent requests, after two warm-up requests |

- `decode_mean_tok_s` is the mean over requests of (completion tokens - 1)
  divided by the time from first to last token. `decode_code_tok_s` and the
  others are the same for one prompt type.
- `total_output_tok_s` is all completion tokens divided by the wall time of the
  batch. Token counts come from the server's usage field.
- `build.py` checks that every batch line follows from its per-request lines.
- Drafting is speculative decoding: MTP (the model's own draft heads) or DSpark.
- Some models stop before 512 tokens; `generated_tokens` has the actual count.
