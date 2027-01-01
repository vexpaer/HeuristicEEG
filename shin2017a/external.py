"""Zero-shot transfer. No target calibration and no target based model selection."""

from pathlib import Path
import time
import edfio
import numpy as np
from scipy.signal import resample_poly
import mne
from data import SPLIT, read, put, load, sha
from fetch_external import checksums, HERE
import grammar as g
from search import table


def mapping(labels):
    pos = {
        k.lower(): v
        for k, v in mne.channels.make_standard_montage("standard_1005")
        .get_positions()["ch_pos"]
        .items()
    }
    src = np.array([pos[s.rstrip(".").lower()] for s in labels])
    dst = np.array([pos[s.lower()] for s in read(SPLIT)["channels"]])
    distance = np.linalg.norm(dst[:, None] - src[None], axis=-1)
    w = np.zeros_like(distance)
    for d, row in zip(distance, w):
        idx = np.argsort(d)[:4]
        row[idx] = np.maximum(1e-8, d[idx]) ** -2
    return w / w.sum(1, keepdims=True)


def train():
    names = ["l_burst", "m_burst", "r_burst"]
    code = g.source(names).replace("14,200", "4,200").replace("[:,2:12]", "[:,:4]")
    use = g.compile_source(code)["features"]
    rows = []
    labels = []
    for s in read(SPLIT)["folds"][0]["train"]:
        x, y, _ = load(s)
        rows.extend(use(t[:, 400:1200]) for t in x)
        labels.extend(y)
    w = g.fit(np.stack(rows), np.array(labels), "group")
    d = Path("models/transfer")
    d.mkdir(parents=True, exist_ok=True)
    (d / "predict.py").write_bytes(code.encode())
    (d / "weights.bin").write_bytes(w.tobytes())
    return g.compile_source(code)["score"], w


def run():
    tic = time.perf_counter()
    score, w = train()
    records = []
    exclusions = {}
    hashes = checksums()
    layout = None
    for s in range(1, 110):
        group = []
        sub = f"S{s:03}"
        for run_id in (4, 8, 12):
            name = f"{sub}/{sub}R{run_id:02}.edf"
            path = HERE / name
            assert sha(path) == hashes[name]
            f = edfio.read_edf(path)
            if len(f.signals) != 64 or any(
                c.sampling_frequency != 160 for c in f.signals
            ):
                exclusions[sub] = "nonstandard sampling rate or layout"
                break
            if layout is None:
                layout = f.labels
                M = mapping(layout)
                np.savetxt("models/transfer/mapping.csv", M, delimiter=",")
            if f.labels != layout:
                exclusions[sub] = "channel order mismatch"
                break
            raw = np.stack([c.data for c in f.signals])
            a = M @ raw
            a -= a.mean(0)
            events = [e for e in f.annotations if e.text in ("T1", "T2")]
            if not events or any(
                round(e.onset * 160) + 640 > a.shape[1] for e in events
            ):
                exclusions[sub] = "missing or truncated 4 s event"
                break
            for j, e in enumerate(events):
                t = round(e.onset * 160)
                x = resample_poly(a[:, t : t + 640], 5, 4, axis=1)
                z = float(score(x, w))
                assert np.isfinite(z)
                group.append(
                    dict(
                        subject=sub,
                        run=run_id,
                        trial=j + 1,
                        label=int(e.text == "T2"),
                        score=z,
                        prediction=int(z > 0),
                    )
                )
        if sub not in exclusions:
            records.extend(group)
    table("results/external.csv", records)
    put(
        "results/external.json",
        dict(
            exclusions=exclusions,
            layout=layout,
            hashes=hashes,
            wall=time.perf_counter() - tic,
        ),
    )


if __name__ == "__main__":
    run()
