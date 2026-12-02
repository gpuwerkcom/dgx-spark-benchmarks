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
- config_name: chat
  data_files:
  - split: train
    path: data/chat_runs.csv
---

# DGX Spark vLLM serving benchmarks

Raw `vllm bench serve` logs from NVIDIA GB10 machines (DGX Spark class, 128 GB
unified memory), parsed into two tables:

- **`runs`** (22 rows): `vllm bench serve` with random prompts, September and
  November 2026.
- **`chat_runs`** (108 rows): the same 12 chat prompts against 8 models on
  1 December 2026; three were run with and without drafting.

The two tables use different scripts, prompts and vLLM builds. Do not compare a
row in one with a row in the other.

## 1 December 2026: 8 models, same prompts

| Model | Precision | Drafting | Machine | One user | Total at 4 | Total at 16 |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | NVFP4 | MTP, 3 tokens | ASUS GX10 | 118.7 | 250.4 | 470.0 |
| Qwen3.6-35B-A3B | NVFP4 | none | ASUS GX10 | 81.4 | 188.9 | 356.5 |
| gpt-oss-20b | MXFP4 | none | ASUS GX10 | 46.9 | 134.4 | 319.6 |
| gpt-oss-20b | MXFP4 | none | DGX Spark | 46.0 | 133.6 | 315.9 |
| Inkling 2 Mini | native NVFP4/MXFP8 | DSpark, 7 tokens | ASUS GX10 | 43.3 | 87.1 | 198.1 |
| Inkling 2 Mini | native NVFP4/MXFP8 | none | ASUS GX10 | 37.9 | 83.1 | 166.1 |
| Ling 3.2 Air | NVFP4A16 | MTP, 3 tokens | ASUS GX10 | 40.1 | 93.5 | 170.6 |
| gpt-oss-120b | MXFP4 | none | DGX Spark | 34.6 | 83.7 | 141.1 |
| Gemma 4 26B-A4B | NVFP4 | none | DGX Spark | 30.0 | 110.2 | 284.5 |
| Qwen3.8-27B | NVFP4 | MTP, 3 tokens | DGX Spark | 25.3 | 82.9 | 224.3 |
| Qwen3.8-27B | NVFP4 | none | DGX Spark | 12.2 | 45.3 | 150.4 |
| Gemma 4 31B (dense) | NVFP4 | none | ASUS GX10 | 6.9 | 27.5 | 103.3 |

Tok/s, mean of three runs, no failed requests. "One user" is decode speed for
one request at a time; the totals are all output tokens over wall time at 4 and
16 concurrent requests. Two more models did not start on this build (Kolibri
1.1 and Raon-1 mini); their logs are included.

## September and November 2026: `vllm bench serve`

| Run | Date | Model and weights | Engine | Machines |
|---|---|---|---|---|
| `2026-09-02-qwen3-coder-30b-awq` | 2 Sep 2026 | Qwen3-Coder-30B-A3B-Instruct, `QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ` | vLLM 0.27.1 | One GB10 (Lenovo ThinkStation PGX) |
| `2026-09-02-llama-3.3-70b-awq` | 2 Sep 2026 | Llama-3.3-70B-Instruct, `casperhansen/llama-3.3-70b-instruct-awq` | vLLM 0.27.1 | One GB10 (Lenovo ThinkStation PGX) |
| `2026-11-12-qwen3-32b-awq` | 12 Nov 2026 | Qwen3-32B, `Qwen/Qwen3-32B-AWQ` | vLLM 0.33.0 | One GB10 (TP=1) and two GB10 over one ConnectX-7 cable (TP=2) |

### Headline numbers

| Measurement | Result |
|---|---|
| Qwen3-Coder 30B-A3B AWQ, one request, 128 in / 512 out | 80.9 tok/s output, 12.3 ms per token |
| Llama 3.3 70B AWQ, one request, 128 in / 512 out | 6.0 tok/s output, 167 ms per token |
| Prefill, one 8,192-token prompt (median time to first token) | 30B-A3B: 1.44 s (about 5,705 tok/s); 70B: 20.96 s (about 391 tok/s) |
| Peak total throughput, 512 in / 256 out | 30B-A3B: 3,235 tok/s at 256 concurrent; 70B: 485 tok/s at 128 concurrent, falling to 300 at 256 |
| Longest prompt tested | 30B-A3B: 262,080-token prompts, median first token after 447 s; 70B: 131,008-token prompts, 639 s |
| Qwen3-32B AWQ, one request, 1,024 in / 256 out | One Spark 11.5 tok/s; two Sparks (TP=2) 20.1 tok/s, 1.75 times |
| Qwen3-32B AWQ, 16 concurrent | One Spark 101 tok/s output; two Sparks 165 tok/s, 1.63 times |

Every figure in this section is a row in `data/runs.csv` and a block in `raw/`.

## Files

| Path | What it is |
|---|---|
| `raw/qwen3-coder-30b-awq-spark.txt`, `raw/llama33-70b-spark.txt` | Full logs of the 2 September runs: server flags, KV-cache size, each `vllm bench serve` invocation and its result block |
| `raw/qwen3-32b-awq-two-node.txt` | The 12 November one-versus-two-Spark run, including an NCCL `all_reduce` test over RoCE |
| `data/runs.csv`, `data/runs.jsonl` | One row per result block: run, model, weights, engine, nodes, tensor parallel, workload, and the vLLM metrics (throughput, TTFT, TPOT) |
| `raw/gb10-2026-12-01/` | The 1 December logs: server command, batch results, per-request results, and power, clock and temperature every 2 s. The two failed starts are short logs |
| `data/chat_runs.csv`, `data/chat_runs.jsonl` | One row per batch: model, weights and revision, precision, drafting, machine, concurrency, run, throughput, decode speed by prompt type, time to first token |
| `scripts/gb10-2026-12-01/` | `bench.py` (the prompts and the client) and `run.sh` (the server launch) |
| `build.py` | Regenerates `data/` from `raw/` (Python standard library only). `python3 build.py --check` fails if they differ |
| `METHOD.md` | How the runs were made and how to repeat them |
| `LICENSE` | CC BY 4.0 |

## What this is not

- **Not a leaderboard.** Three dates, different vLLM versions and different
  prompts. Compare rows from the same date and script only.
- **The December runs used two machines.** gpt-oss-20b ran on both and differed
  by about 2%, but check the machine column before comparing rows. They are
  one-day results on 12 prompts, at up to 16 concurrent requests.
- **Speed only.** Nothing here measures the quality of a model's answers.
- **One unit per configuration.** GB10 machines from different makers share the
  chip and memory, but cooling and firmware differ, and so can sustained clocks.
- **AWQ 4-bit only** in the September and November runs.
- **Synthetic prompts** in the September and November runs (`vllm bench serve`
  random dataset). The long-context sections are titled "one real prompt" in the September logs,
  but their invocations show the random dataset: 2 prompts of 262,080 tokens
  (30B-A3B) or 131,008 tokens (70B), one at a time.

## Provenance and disclosure

The runs were made by GPUwerk (https://gpuwerk.com), which rents dedicated DGX
Spark-class machines. The September runs used one GPUwerk machine. The November
pair is a partner-hosted two-machine cluster in the United States, rented
through GPUwerk. The December runs used two rented GB10 machines, an ASUS GX10
and an NVIDIA DGX Spark. The September logs are unedited. In the November file,
host names and addresses were removed from the NCCL lines (the file says so at
the top). Each December file joins one run's log, its per-request results and
its GPU samples. The same numbers, with context and third-party results, are on
https://gpuwerk.com/docs/benchmarks/ (September and November) and
https://gpuwerk.com/blog/inkling-2-mini-vs-qwen-dgx-spark/ (December).

## Licence

CC BY 4.0. Use the data and the logs for anything, with attribution to GPUwerk
and a link to this dataset.

## Citation

```
GPUwerk (2026). DGX Spark vLLM serving benchmarks (raw logs). https://gpuwerk.com/docs/benchmarks/
```
