"""Import signed-off metadata and read only participants requested by an experiment."""

import os, hashlib, json, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("EEG_BENCH", r"E:\eeg-fnirs bench"))
EPOCH = ROOT / "data/preprocessed/Shin2017_hBCI"
OUT = ROOT / "outputs/shin2017_unimodal_seed42"
SPLIT = Path("study/split.json")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def put(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes(
        (json.dumps(x, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode()
    )


def audit():
    m = read(OUT / "mi/splits.json")
    prep = read(EPOCH / "verification.json")
    assert prep["status"] == read(OUT / "verification.json")["status"] == "passed"
    assert {e["subject"]: e["epoch_sha256"] for e in prep["epoch_files"]} == {
        k: v["sha256"] for k, v in m["subjects"].items()
    }
    with zipfile.ZipFile(next((ROOT / "outputs").glob("Shin2017_Shin2018_*.zip"))) as z:
        original = json.loads(z.read("Shin2017_subject_splits.json"))
    assert m["protocol"]["labels"] == ["LMI", "RMI"] and m["protocol"]["EEG"] == [
        -2.0,
        12.0,
    ]
    assert m["task"] == "mi" and len(m["trials"]) == 1740
    people = list(m["subjects"])
    assert sorted(s for f in m["folds"] for s in f["test"]) == people
    for i, f in enumerate(m["folds"]):
        assert all(original["folds"][i][k] == v for k, v in f.items())
        assert sorted(sum(f.values(), [])) == people and len(f["validation"]) == 3
    config = read(OUT / "config.json")
    assert (
        config["seed"] == 42 and config["selection"] == "validation balanced accuracy"
    )
    refs = {k: v[1] for k, v in config["models"].items() if v[0] == "EEG"}
    assert len(refs) == 7
    put(
        SPLIT,
        dict(
            folds=m["folds"],
            channels=m["channels"]["EEG"],
            subjects=m["subjects"],
            references=refs,
            provenance={
                p.name: sha(p)
                for p in [
                    OUT / "mi/splits.json",
                    EPOCH / "verification.json",
                    OUT / "config.json",
                    ROOT / "shin2017_unimodal/run.py",
                    ROOT / "shin2018_unimodal/run.py",
                ]
            },
        ),
    )


def load(subject):
    spec = read(SPLIT)
    file = EPOCH / (subject + ".npz")
    assert sha(file) == spec["subjects"][subject]["sha256"]
    with np.load(file, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        assert (
            meta["subject"] == subject
            and meta["tasks"] == ["mi", "ma"] * 3
            and meta["eeg_fs"] == 200
        )
        assert meta["eeg_ch"] == spec["channels"] and meta["class_names"]["mi"] == [
            "LMI",
            "RMI",
        ]
        x = z["X_eeg"][::2].reshape(60, 30, 2800)
        y = z["y"][::2].reshape(60).astype(int)
    assert x.dtype == np.float32 and np.isfinite(x).all() and set(y) == {0, 1}
    assert (y.reshape(3, 20).sum(1) == 10).all()
    ids = [f"{subject}:r{r:02}:t{t:02}" for r in [1, 3, 5] for t in range(1, 21)]
    return x, y, ids


if __name__ == "__main__":
    audit()
    print(read(SPLIT)["references"])
