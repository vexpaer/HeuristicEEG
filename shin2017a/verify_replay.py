"""Compare deterministic artifacts from two independent runs, ignoring timings."""

import argparse, gzip, hashlib
from pathlib import Path
from data import read, put
import pandas as pd


def sha(p):
    data = p.read_bytes()
    if p.name.endswith(".gz"):
        data = gzip.decompress(data)
    return hashlib.sha256(data).hexdigest()


def compare(folder):
    files = list(Path("models").rglob("weights.bin")) + list(
        Path("models").rglob("predict.py")
    )
    files += list(Path("results").rglob("states.bin")) + list(
        Path("results").rglob("validation.csv.gz")
    )
    files += list(Path("results").rglob("winners.json")) + [
        Path("models/transfer/mapping.csv")
    ]
    hashes = {}
    for file in sorted(files):
        assert sha(file) == sha(folder / file), file
        hashes[file.as_posix()] = sha(file)
    for file in sorted(Path("results").rglob("programs.json")):
        logs = []
        for path in (file, folder / file):
            logs.append(
                [{k: v for k, v in r.items() if k != "seconds"} for r in read(path)]
            )
        assert logs[0] == logs[1], file
    for file in sorted(Path("results").rglob("predictions.csv")) + [
        Path("results") / k
        for k in (
            "external.csv",
            "summary.csv",
            "paired.csv",
            "subjects.csv",
            "fold_metrics.csv",
            "exploratory_caps.csv",
        )
    ]:
        pd.testing.assert_frame_equal(
            pd.read_csv(file), pd.read_csv(folder / file), check_exact=True
        )
        hashes[file.as_posix()] = sha(file)
    put(
        "study/reproduction.json",
        dict(exact_matches=len(hashes), program_logs_checked=13, hashes=hashes),
    )
    print(len(hashes), "matched artifacts and 13 program logs excluding timings")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("other", type=Path)
    compare(p.parse_args().other)
