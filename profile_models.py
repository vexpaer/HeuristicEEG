"""Development-only profile, one CPU thread, batch size one, in-memory input/state."""

import time, tracemalloc, platform, sys, gc
from pathlib import Path
import numpy as np
import psutil
from threadpoolctl import threadpool_info
from data import load, read, put, SPLIT
import search
import grammar as g
import compact


def measure(func, x, n=15):
    for t in x[:3]:
        func(t)
    times = []
    gc.disable()
    try:
        for t in x[:n]:
            start = time.perf_counter_ns()
            z = func(t)
            times.append((time.perf_counter_ns() - start) / 1e6)
            assert np.isfinite(z)
    finally:
        gc.enable()
    tracemalloc.start()
    func(x[0])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(
        ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        peak_bytes=int(peak),
        repeats=len(times),
    )


def export(i, name, code, w):
    d = Path(f"models/fold{i}/{name}")
    d.mkdir(exist_ok=True, parents=True)
    (d / "predict.py").write_bytes(code.encode())
    (d / "weights.bin").write_bytes(w.tobytes())
    return d


def profile(i):
    x = load(read(SPLIT)["folds"][i]["validation"][0])[0]
    dest = Path(f"results/fold{i}")
    rows = []
    for arm in ("evolution", "random"):
        d = dest / arm
        winners = read(d / "winners.json")
        for j in range(128):
            r, code, w = search.recover(d, j)
            fn = g.compile_source(code)["score"]
            perf = measure(lambda t: fn(t, w), x, 45 if j in winners.values() else 15)
            rows.append(
                dict(
                    arm=arm,
                    id=j,
                    ba=r["ba"],
                    source=r["source"],
                    parameters=w.nbytes,
                    other=0,
                    bytes=r["bytes"],
                    **perf,
                )
            )
            for name, idx in winners.items():
                if j == idx and (arm == "evolution" or name == "HL"):
                    export(i, name if arm == "evolution" else "Random", code, w)
    if i == 0:
        compact.register()
        for name, stage, j in [("Manual", "r2", 17), ("R1", "r1", 33)]:
            r, code, w = search.recover(Path("results/manual") / stage, j)
            export(i, name, code, w)
            fn = g.compile_source(code)["score"]
            rows.append(
                dict(
                    arm=name,
                    id=j,
                    ba=r["ba"],
                    source=r["source"],
                    parameters=w.nbytes,
                    other=0,
                    bytes=r["bytes"],
                    **measure(lambda t: fn(t, w), x, 45),
                )
            )
    for r in rows:
        # An efficiency frontier based on validation only, within arm and fold.
        r["pareto"] = not any(
            s["arm"] == r["arm"]
            and s["bytes"] <= r["bytes"]
            and s["ms"] <= r["ms"]
            and s["ba"] >= r["ba"]
            and (s["bytes"] < r["bytes"] or s["ms"] < r["ms"] or s["ba"] > r["ba"])
            for s in rows
        )
    search.table(dest / "profile.csv", rows)


if __name__ == "__main__":
    put(
        "results/environment.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            cpu=platform.processor(),
            logical=psutil.cpu_count(),
            libraries=[
                {k: v for k, v in p.items() if k != "filepath"}
                for p in threadpool_info()
            ],
        ),
    )
    for i in range(5):
        profile(i)
        print(i, flush=True)
