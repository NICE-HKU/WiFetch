"""Wait until the GPU is idle before a measured run (the GPU is shared with the user's own work).

Between our runs our processes do not compute on the GPU, so utilization above `threshold` over a few samples means
someone else is using it: wait (polling every `poll` s, never touching the other job) and log the pause.

  python -m transport.common.gpu_guard --log transport/results/gpu_guard.jsonl --label "L08 t1 closed"
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time


def gpu_util(samples: int = 5, interval: float = 1.0) -> float:
    """Median GPU utilization (%) over `samples` nvidia-smi readings (nan if nvidia-smi is unavailable)."""
    vals = []
    for i in range(samples):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            vals.append(float(out.strip().splitlines()[0]))
        except Exception:
            pass
        if i + 1 < samples:
            time.sleep(interval)
    if not vals:
        return float("nan")
    vals.sort()
    return vals[len(vals) // 2]


def wait_gpu_idle(label: str = "", log_path: str | None = None, threshold: float = 30.0, poll: float = 60.0) -> float:
    """Block until the GPU's median utilization is <= threshold; return the seconds waited (0 if idle at once)."""
    t0 = time.time()
    u = gpu_util()
    busy_since = None
    while u == u and u > threshold:
        if busy_since is None:
            busy_since = time.time()
            print(f"[gpu-guard] GPU busy ({u:.0f} %) before '{label}' - not ours; pausing (polling every {poll:.0f} s)",
                  flush=True)
        time.sleep(poll)
        u = gpu_util()
    waited = time.time() - t0 if busy_since is not None else 0.0
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(label=label, t=time.strftime("%Y-%m-%d %H:%M:%S"), util_pct=u,
                                    waited_s=round(waited, 1), paused=busy_since is not None)) + "\n")
    if busy_since is not None:
        print(f"[gpu-guard] GPU idle again ({u:.0f} %) after {waited / 60:.1f} min; starting '{label}'", flush=True)
    return waited


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--log", default=None)
    ap.add_argument("--threshold", type=float, default=30.0)
    ap.add_argument("--poll", type=float, default=60.0)
    a = ap.parse_args(argv)
    wait_gpu_idle(a.label, a.log, a.threshold, a.poll)


if __name__ == "__main__":
    main()
