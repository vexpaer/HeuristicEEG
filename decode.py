"""Example host for a single, already preprocessed EEG epoch. No training imports."""

import argparse
from pathlib import Path
import numpy as np
import runpy


def decode(model, x):
    model = Path(model)
    assert x.shape == (30, 2800) and np.isfinite(x).all()
    run = runpy.run_path(str(model / "predict.py"))["score"]
    w = np.fromfile(
        model / "weights.bin",
        dtype="<f4" if model.name not in ("FBCSP", "LogMDM", "CSP-LDA") else "u1",
    )
    return float(run(x, w))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "trial", type=Path, help="NumPy .npy, (30,2800), in study/split.json order"
    )
    args = parser.parse_args()
    value = decode(args.model, np.load(args.trial, allow_pickle=False))
    print("RMI" if value > 0 else "LMI", value)
