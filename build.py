#!/usr/bin/env python3
"""Turn the raw vLLM benchmark logs in raw/ into the tables in data/.

data/runs.*       one row per "Serving Benchmark Result" block (vllm bench serve)
data/chat_runs.*  one row per batch of scripts/gb10-2026-12-01/bench.py: three runs
                  at 1, 4 and 16 concurrent requests for each of 12 setups

Standard library only:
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


# --- 1 December 2026: the same 12 chat prompts against each model ---------
CHAT_DIR = "gb10-2026-12-01"
# Model name, precision and drafting per label. Precision is as published with
# the weights; drafting is what the server was started with (see the log).
CHAT = {
    "qwen36-mtp3": ("Qwen3.6-35B-A3B", "NVFP4", "MTP, 3 tokens"),
    "qwen36-plain": ("Qwen3.6-35B-A3B", "NVFP4", "none"),
    "inkling-dspark": ("Inkling 2 Mini", "native NVFP4/MXFP8", "DSpark, 7 tokens"),
    "inkling-plain": ("Inkling 2 Mini", "native NVFP4/MXFP8", "none"),
    "qwen38-mtp3": ("Qwen3.8-27B", "NVFP4", "MTP, 3 tokens"),
    "qwen38-plain": ("Qwen3.8-27B", "NVFP4", "none"),
    "gptoss20b": ("gpt-oss-20b", "MXFP4", "none"),
    "gptoss120b": ("gpt-oss-120b", "MXFP4", "none"),
    "gemma26": ("Gemma 4 26B-A4B", "NVFP4", "none"),
    "gemma31": ("Gemma 4 31B", "NVFP4", "none"),
    "ling-mtp3": ("Ling 3.2 Air", "NVFP4A16", "MTP, 3 tokens"),
}
# Logs of models that did not start, so they have no rows.
CHAT_FAILED = {"kolibri", "raon"}
MACHINES = {"GX10": "ASUS Ascent GX10", "NVIDIA_DGX_Spark": "NVIDIA DGX Spark"}
CHAT_COLUMNS = ["run_id", "date", "model", "weights", "revision", "precision", "drafting", "engine",
                "machine", "concurrency", "run", "requests", "failed_requests", "duration_s",
                "generated_tokens", "total_output_tok_s", "decode_mean_tok_s", "ttft_median_ms",
                "decode_code_tok_s", "decode_prose_tok_s", "decode_json_tok_s", "decode_reason_tok_s",
                "raw_log"]


def parse_chat(path: Path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    m = re.match(r"### (\d{4}-\d\d-\d\d)T\S+ (\S+) (\S+)@([0-9a-f]+)$", lines[0])
    date, label, weights, revision = m.groups()
    if label in CHAT_FAILED:
        assert "SERVE FAILED" in text, path
        return []
    model, precision, drafting = CHAT[label]
    version = re.search(r'\{"version":"([^"]+)"\}', text)[1]
    digest = re.search(r"vllm/vllm-openai@sha256:([0-9a-f]{12})", text)[1]
    machine = MACHINES[lines[2].strip()]
    batches, requests = [], {}
    for line in lines:
        if not line.startswith('{"label"'):
            continue
        d = json.loads(line)
        if "agg_tok_s" in d:
            batches.append(d)
        else:
            requests.setdefault((d["conc"], d["run"]), []).append(d)
    assert len(batches) == 9, (path, len(batches))
    rows = []
    for b in batches:
        # The summary line must follow from the per-request lines below it.
        rs = requests[(b["conc"], b["run"])]
        assert len(rs) == b["n"], path
        assert sum(r.get("ctok") or 0 for r in rs) == b["ctok"], path
        dec = [r["decode"] for r in rs if r.get("decode")]
        assert abs(sum(dec) / len(dec) - b["decode_mean"]) < 0.051, path
        assert abs(b["ctok"] / b["wall_s"] - b["agg_tok_s"]) < 0.06 + b["agg_tok_s"] * 0.001, path
        rows.append({
            "run_id": f"{date}-{label}-{path.name.split('-' + label)[0]}", "date": date, "model": model,
            "weights": weights, "revision": revision, "precision": precision, "drafting": drafting,
            "engine": f"vLLM {version} (image sha256:{digest})", "machine": machine,
            "concurrency": b["conc"], "run": b["run"], "requests": b["n"], "failed_requests": b["failed"],
            "duration_s": b["wall_s"], "generated_tokens": b["ctok"], "total_output_tok_s": b["agg_tok_s"],
            "decode_mean_tok_s": b["decode_mean"], "ttft_median_ms": b["ttft_median_ms"],
            "decode_code_tok_s": b["decode_code"], "decode_prose_tok_s": b["decode_prose"],
            "decode_json_tok_s": b["decode_json"], "decode_reason_tok_s": b["decode_reason"],
            "raw_log": f"raw/{CHAT_DIR}/{path.name}"})
    return rows


def table(rows, columns):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in columns})
    jsonl = "".join(json.dumps({k: r.get(k) for k in columns}, ensure_ascii=False) + "\n" for r in rows)
    return out.getvalue(), jsonl


def render():
    runs = [r for name in RUNS for r in parse(HERE / "raw" / name)]
    chat = [r for p in sorted((HERE / "raw" / CHAT_DIR).glob("*.txt")) for r in parse_chat(p)]
    files = {}
    for name, rows, columns in (("runs", runs, COLUMNS), ("chat_runs", chat, CHAT_COLUMNS)):
        files[HERE / f"data/{name}.csv"], files[HERE / f"data/{name}.jsonl"] = table(rows, columns)
    return files, len(runs), len(chat)


if __name__ == "__main__":
    targets, n_runs, n_chat = render()
    if "--check" in sys.argv:
        stale = [str(p) for p, t in targets.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        print("stale: " + ", ".join(stale) if stale else f"current: {n_runs} + {n_chat} rows")
        sys.exit(1 if stale else 0)
    for p, t in targets.items():
        p.write_text(t, encoding="utf-8")
    print(f"wrote {n_runs} + {n_chat} rows")
