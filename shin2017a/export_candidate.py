"""Materialize any archived candidate without EEG, fitting or network access."""

import argparse
from pathlib import Path
from search import recover
import compact


def materialize(source, index, dest):
    compact.register()
    r, code, w = recover(source, index)
    dest.mkdir(exist_ok=False, parents=True)
    (dest / "predict.py").write_bytes(code.encode())
    (dest / "weights.bin").write_bytes(w.tobytes())
    print(r["atoms"], r["solver"], r["bytes"], "B", r["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "archive",
        type=Path,
        help="trusted archive under results, e.g. results/fold0/evolution",
    )
    p.add_argument("index", type=int)
    p.add_argument("dest", type=Path, help="new directory for predictor and parameters")
    a = p.parse_args()
    if a.index < 0:
        p.error("index must be nonnegative")
    materialize(a.archive, a.index, a.dest)
