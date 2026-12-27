"""Paths, timing and result files shared by all tasks."""
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("CPU_SPEEDUP_DATA", Path.home() / "cpu-speedup"))
RESULTS = ROOT / "results"


def timed(function, items, warmup=5):
    """Run function on every item and return the time of each call in milliseconds."""
    for item in items[:warmup]:
        function(item)
    times = []
    for item in items:
        start = time.perf_counter()
        function(item)
        times.append(1000 * (time.perf_counter() - start))
    return times


def summary(times):
    return {
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "max_ms": round(float(np.max(times)), 2),
        "n": len(times),
    }


def save(task, variant, kind, data):
    folder = RESULTS / task
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{variant}.{kind}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"{task:10s} {variant:14s} {kind:8s} {json.dumps(data)}", flush=True)


def openvino_model(path, threads, streams=1):
    """streams is the number of requests that run at the same time and share the threads."""
    import openvino as ov

    options = {"INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": streams}
    return ov.Core().compile_model(str(path), "CPU", options)
