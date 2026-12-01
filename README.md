---
license: cc-by-4.0
pretty_name: DGX Spark vLLM serving benchmarks (raw logs)
language:
- en
tags:
- benchmark
- vllm
- nvidia
- dgx-spark
- gb10
- llm-inference
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/runs.csv
---

# DGX Spark vLLM serving benchmarks

Raw `vllm bench serve` logs from NVIDIA GB10 machines (DGX Spark class, 128 GB
unified memory), with every result block parsed into one table. Three runs, 22
result rows:

| Run | Date | Model and weights | Engine | Machines |
|---|---|---|---|---|
| `2026-09-02-qwen3-coder-30b-awq` | 2 Sep 2026 | Qwen3-Coder-30B-A3B-Instruct, `QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ` | vLLM 0.27.1 | One GB10 (Lenovo ThinkStation PGX) |
| `2026-09-02-llama-3.3-70b-awq` | 2 Sep 2026 | Llama-3.3-70B-Instruct, `casperhansen/llama-3.3-70b-instruct-awq` | vLLM 0.27.1 | One GB10 (Lenovo ThinkStation PGX) |
| `2026-11-12-qwen3-32b-awq` | 12 Nov 2026 | Qwen3-32B, `Qwen/Qwen3-32B-AWQ` | vLLM 0.33.0 | One GB10 (TP=1) and two GB10 over one ConnectX-7 cable (TP=2) |

## Headline numbers

| Measurement | Result |
|---|---|
| Qwen3-Coder 30B-A3B AWQ, one request, 128 in / 512 out | 80.9 tok/s output, 12.3 ms per token |
| Llama 3.3 70B AWQ, one request, 128 in / 512 out | 6.0 tok/s output, 167 ms per token |
| Prefill, one 8,192-token prompt (median time to first token) | 30B-A3B: 1.44 s (about 5,705 tok/s); 70B: 20.96 s (about 391 tok/s) |
| Peak total throughput, 512 in / 256 out | 30B-A3B: 3,235 tok/s at 256 concurrent; 70B: 485 tok/s at 128 concurrent, falling to 300 at 256 |
| Longest prompt tested | 30B-A3B: 262,080-token prompts, median first token after 447 s; 70B: 131,008-token prompts, 639 s |
| Qwen3-32B AWQ, one request, 1,024 in / 256 out | One Spark 11.5 tok/s; two Sparks (TP=2) 20.1 tok/s, 1.75 times |
| Qwen3-32B AWQ, 16 concurrent | One Spark 101 tok/s output; two Sparks 165 tok/s, 1.63 times |

Every figure above is a row in `data/runs.csv` and a block in `raw/`.

## Files

| Path | What it is |
|---|---|
| `raw/qwen3-coder-30b-awq-spark.txt`, `raw/llama33-70b-spark.txt` | Full logs of the 2 September runs: server flags, KV-cache size, each `vllm bench serve` invocation and its result block |
| `raw/qwen3-32b-awq-two-node.txt` | The 12 November one-versus-two-Spark run, including an NCCL `all_reduce` test over RoCE |
| `data/runs.csv`, `data/runs.jsonl` | One row per result block: run, model, weights, engine, nodes, tensor parallel, workload, and the vLLM metrics (throughput, TTFT, TPOT) |
| `build.py` | Regenerates `data/` from `raw/` (Python standard library only). `python3 build.py --check` fails if they differ |
| `METHOD.md` | How the runs were made and how to repeat them |
| `LICENSE` | CC BY 4.0 |

## What this is not

- **Not a leaderboard.** Two models on one machine in September and one model on
  one pair in November, with different vLLM versions. Compare rows within a run.
- **AWQ 4-bit only.** No FP8, NVFP4 or GGUF here; no gpt-oss.
- **One unit per configuration.** GB10 machines from different makers share the
  chip and memory, but cooling and firmware differ, and so can sustained clocks.
- **Synthetic prompts** throughout (`vllm bench serve` random dataset). The
  long-context sections are titled "one real prompt" in the September logs,
  but their invocations show the random dataset: 2 prompts of 262,080 tokens
  (30B-A3B) or 131,008 tokens (70B), one at a time.

## Provenance and disclosure

The runs were made by GPUwerk (https://gpuwerk.com), which rents dedicated DGX
Spark-class machines. The September runs used one GPUwerk machine. The November
pair is a partner-hosted two-machine cluster in the United States, rented
through GPUwerk. The logs are unedited apart from the November file, where host
names and addresses were removed from the NCCL lines (the file says so at the
top). The same numbers, with context and third-party results, are on
https://gpuwerk.com/docs/benchmarks/.

## Licence

CC BY 4.0. Use the data and the logs for anything, with attribution to GPUwerk
and a link to this dataset.

## Citation

```
GPUwerk (2026). DGX Spark vLLM serving benchmarks (raw logs). https://gpuwerk.com/docs/benchmarks/
```
