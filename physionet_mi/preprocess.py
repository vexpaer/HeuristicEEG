"""Protocol C.5. Explicit partitions. No test epoch cache before the final lock."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import mne
from .download import CACHE, OUT, manifest, digest

PARTS = {"train": range(1, 71), "validation": range(71, 90), "test": range(90, 110)}
RUNS = (4, 6, 8, 10, 12, 14)
NAMES = ["left fist", "right fist", "both fists", "both feet"]
CHANNELS = "FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6 FP1 FPZ FP2 AF7 AF3 AFZ AF4 AF8 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 POZ PO4 PO8 O1 OZ O2 IZ".split()
LOCAL = CACHE / "physionet_mi"


def save(p, x):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes((json.dumps(x, indent=2, allow_nan=False) + "\n").encode())


def labels(run, code):
    assert run in RUNS and code in ("T1", "T2")
    return int(code == "T2") + 2 * int(run in (6, 10, 14))


def epochs(s, r, hashes):
    rel = f"S{s:03}/S{s:03}R{r:02}.edf"
    assert digest(CACHE / rel) == hashes[rel]
    raw = mne.io.read_raw_edf(CACHE / rel, preload=True, verbose="ERROR")
    raw.rename_channels({k: k.upper().rstrip(".") for k in raw.ch_names})
    assert len(raw.ch_names) == 64 and not raw.info["bads"]
    raw.reorder_channels(CHANNELS)
    hz = int(raw.info["sfreq"])
    assert hz in (128, 160)
    raw.set_eeg_reference("average", verbose=False)
    raw.filter(0.3, None, verbose=False)
    raw.notch_filter(60, verbose=False)
    # MNE's FFT resampling truncates the spectrum at the new Nyquist (64 Hz).
    if hz != 128:
        raw.resample(128, method="fft", verbose=False)
    raw.resample(200, method="fft", verbose=False)
    arr = raw.get_data(units="uV")
    events, mapping = mne.events_from_annotations(raw, verbose=False)
    reverse = {v: k for k, v in mapping.items()}
    windows = []
    trials = []
    dropped = []
    for j, (onset, _, code) in enumerate(events):
        token = reverse[code]
        if token == "T0":
            continue
        start = int(onset)
        row = dict(
            subject=s, run=r, event=j, offset_200hz=start, label=labels(r, token)
        )
        if start + 800 > arr.shape[-1]:
            dropped.append(dict(**row, available=arr.shape[-1] - start))
            continue
        windows.append(arr[:, start : start + 800])
        trials.append(row)
    X = np.stack(windows).astype("<f4")
    assert np.isfinite(X).all() and X.shape == (len(trials), 64, 800)
    return (
        X,
        trials,
        dict(subject=s, run=r, hz=hz, retained=len(trials), dropped=dropped),
    )


def prepare(part, hashes):
    if part == "test":
        from .experiment import verify_lock

        verify_lock()
    LOCAL.mkdir(exist_ok=True, parents=True)
    dest = LOCAL / part
    dest.mkdir(exist_ok=True)
    allrows = []
    audits = []
    output = {}
    for s in PARTS[part]:
        file = dest / f"S{s:03}.npy"
        meta = file.with_suffix(".json")
        stamp = digest(Path(__file__))
        record = json.loads(meta.read_text()) if meta.exists() else {}
        if (
            record.get("script") != stamp
            or not file.exists()
            or digest(file) != record.get("sha256")
        ):
            batches, rows, runs = zip(*(epochs(s, r, hashes) for r in RUNS))
            tmp = file.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, np.concatenate(batches), allow_pickle=False)
            os.replace(tmp, file)
            record = dict(
                script=stamp, sha256=digest(file), trials=sum(rows, []), runs=runs
            )
            save(meta, record)
        allrows += record["trials"]
        audits += record["runs"]
        output[str(s)] = record["sha256"]
        if s % 10 == 0 or s == PARTS[part][-1]:
            print(part, s, len(allrows), flush=True)
    dropped = [v for r in audits for v in r["dropped"]]
    assert len(allrows) == dict(train=6300, validation=1734, test=1803)[part]
    assert [(r["subject"], r["run"]) for r in dropped] == (
        [(104, 8)] if part == "test" else []
    )
    save(
        OUT / f"{part}_audit.json",
        dict(
            partition=part,
            preprocess_sha256=digest(Path(__file__)),
            subjects=list(PARTS[part]),
            shape=[len(allrows), 64, 800],
            channels=CHANNELS,
            classes=NAMES,
            counts=np.bincount([r["label"] for r in allrows], minlength=4).tolist(),
            native_hz={str(k): sum(a["hz"] == k for a in audits) for k in (128, 160)},
            dropped=dropped,
            epoch_digests=output,
        ),
    )


def batches(part):
    if part == "test":
        from .experiment import verify_lock

        verify_lock()
    audit = json.loads((OUT / f"{part}_audit.json").read_text())
    assert audit["preprocess_sha256"] == digest(Path(__file__))
    for s in PARTS[part]:
        p = LOCAL / part / f"S{s:03}.npy"
        meta = json.loads(p.with_suffix(".json").read_text())
        assert digest(p) == audit["epoch_digests"][str(s)] == meta["sha256"]
        yield np.load(p, allow_pickle=False), meta["trials"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("partition", choices=["train", "validation", "test"])
    prepare(p.parse_args().partition, manifest())
