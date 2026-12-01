#!/usr/bin/env python3
"""Turn the raw vLLM benchmark logs in raw/ into data/runs.csv and data/runs.jsonl.

One row per "Serving Benchmark Result" block. Standard library only:
    python3 build.py           # write data/
    python3 build.py --check   # exit 1 if data/ is stale
"""
import csv
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Facts the logs do not carry themselves, from GPUwerk's benchmarks page
# (https://gpuwerk.com/docs/benchmarks/) and model registry at the time.
RUNS = {
    "qwen3-coder-30b-awq-spark.txt": {
        "run_id": "2026-09-02-qwen3-coder-30b-awq", "date": "2026-09-02",
        "model": "Qwen3-Coder-30B-A3B-Instruct", "weights": "QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ",
        "quantization": "AWQ 4-bit", "engine": "vLLM 0.27.1", "nodes": 1, "tensor_parallel": 1,
        "hardware": "One GB10 machine (Lenovo ThinkStation PGX), 128 GB unified memory",
    },
    "llama33-70b-spark.txt": {
        "run_id": "2026-09-02-llama-3.3-70b-awq", "date": "2026-09-02",
        "model": "Llama-3.3-70B-Instruct", "weights": "casperhansen/llama-3.3-70b-instruct-awq",
        "quantization": "AWQ 4-bit", "engine": "vLLM 0.27.1", "nodes": 1, "tensor_parallel": 1,
        "hardware": "One GB10 machine (Lenovo ThinkStation PGX), 128 GB unified memory",
    },
    "qwen3-32b-awq-two-node.txt": {
        "run_id": "2026-11-12-qwen3-32b-awq", "date": "2026-11-12",
        "model": "Qwen3-32B", "weights": "Qwen/Qwen3-32B-AWQ",
        "quantization": "AWQ 4-bit", "engine": "vLLM 0.33.0", "nodes": None, "tensor_parallel": None,
        "hardware": "Two GB10 machines, 128 GB each, one ConnectX-7 cable (200 Gb/s), DGX OS 7",
    },
}

METRICS = {
    "Successful requests": "successful_requests",
    "Failed requests": "failed_requests",
    "Maximum request concurrency": "max_concurrency",
    "Benchmark duration (s)": "duration_s",
    "Total input tokens": "input_tokens",
    "Total generated tokens": "generated_tokens",
    "Request throughput (req/s)": "request_throughput_rps",
    "Output token throughput (tok/s)": "output_tok_s",
    "Peak output token throughput (tok/s)": "peak_output_tok_s",
    "Total token throughput (tok/s)": "total_tok_s",
    "Mean TTFT (ms)": "ttft_mean_ms",
    "Median TTFT (ms)": "ttft_median_ms",
    "P99 TTFT (ms)": "ttft_p99_ms",
    "Mean TPOT (ms)": "tpot_mean_ms",
    "Median TPOT (ms)": "tpot_median_ms",
    "P99 TPOT (ms)": "tpot_p99_ms",
}
COLUMNS = (["run_id", "date", "model", "weights", "quantization", "engine", "hardware", "nodes",
            "tensor_parallel", "section", "input_len", "output_len", "raw_log"] + list(METRICS.values()))


def num(v):
    v = v.strip()
    try:
        return int(v)
    except ValueError:
        return float(v)


def parse(path: Path):
    text = path.read_text(encoding="utf-8")
    meta = RUNS[path.name]
    rows = []
    sections = re.split(r"^### ", text, flags=re.M)[1:]
    for sec in sections:
        title = sec.splitlines()[0].strip()
        for block in re.findall(r"=+ Serving Benchmark Result =+\n(.*?)\n=+", sec, re.S):
            row = dict(meta)
            row.update({"section": title, "raw_log": f"raw/{path.name}"})
            m = re.search(r"random_input_len=(\d+), random_output_len=(\d+)", sec)
            row["input_len"], row["output_len"] = (int(m[1]), int(m[2])) if m else (None, None)
            if path.name == "qwen3-32b-awq-two-node.txt":
                tp = int(re.match(r"TP=(\d)", title)[1])
                row["tensor_parallel"], row["nodes"] = tp, tp
            for line in block.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    if k.strip() in METRICS:
                        row[METRICS[k.strip()]] = num(v)
            rows.append(row)
    return rows


def render():
    rows = [r for name in RUNS for r in parse(HERE / "raw" / name)]
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in COLUMNS})
    jsonl = "".join(json.dumps({k: r.get(k) for k in COLUMNS}, ensure_ascii=False) + "\n" for r in rows)
    return out.getvalue(), jsonl, rows


if __name__ == "__main__":
    csv_text, jsonl, rows = render()
    targets = {HERE / "data/runs.csv": csv_text, HERE / "data/runs.jsonl": jsonl}
    if "--check" in sys.argv:
        stale = [str(p) for p, t in targets.items() if not p.exists() or p.read_text() != t]
        print("stale: " + ", ".join(stale) if stale else f"current: {len(rows)} rows")
        sys.exit(1 if stale else 0)
    for p, t in targets.items():
        p.write_text(t)
    print(f"wrote {len(rows)} rows")
