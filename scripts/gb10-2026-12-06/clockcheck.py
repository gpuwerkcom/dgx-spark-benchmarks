#!/usr/bin/env python3
"""GB10 clock check: 45 s of bf16 8192x8192 matmuls on the GPU while nvidia-smi samples
the SM clock, power, temperature and active clock event reasons once a second.
Prints one JSON line: TFLOP/s, median/min SM clock, median power, reasons seen.
Read-only apart from the GPU load. Run with nothing else on the GPU."""
import json, statistics as st, subprocess, sys, threading, time
import torch

SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 45
N = 8192
Q = "clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active,utilization.gpu"
samples, stop = [], threading.Event()


def sampler():
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        try:
            c, p, t, r, u = [x.strip() for x in out.split(",")]
            samples.append({"t": round(time.time(), 1), "mhz": float(c), "w": float(p), "temp": float(t), "reasons": r, "util": float(u)})
        except ValueError:
            pass
        stop.wait(1)


a = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
b = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
for _ in range(5):
    a @ b
torch.cuda.synchronize()
th = threading.Thread(target=sampler); th.start()
t0, n = time.perf_counter(), 0
while time.perf_counter() - t0 < SECS:
    for _ in range(20):
        a @ b
    torch.cuda.synchronize(); n += 20
dt = time.perf_counter() - t0
stop.set(); th.join()
busy = [s for s in samples if s["util"] >= 50] or samples
print(json.dumps({
    "tflops": round(2 * N ** 3 * n / dt / 1e12, 1), "seconds": round(dt, 1), "matmuls": n,
    "mhz_median": st.median(s["mhz"] for s in busy), "mhz_min": min(s["mhz"] for s in busy),
    "w_median": round(st.median(s["w"] for s in busy), 1), "w_max": max(s["w"] for s in busy),
    "temp_max": max(s["temp"] for s in busy), "reasons": sorted({s["reasons"] for s in busy}),
    "samples": len(busy), "torch": torch.__version__}))
