"""Recreate reports, or reproduce the experiment in a clean checkout."""

from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd):
    print(">", *cmd, flush=True)
    subprocess.run([sys.executable, "-u", "-m", *cmd], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="download, construct, select and reproduce the one fixed test",
    )
    args = parser.parse_args()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["PYTHONUTF8"] = "1"
    p = "physionet_mi."
    if args.full:
        # The release lock must be reproduced before scoring. Never repick a winner on test.
        lock = ROOT / "physionet_mi/results/lock.json"
        original = lock.read_bytes()
        run(p + "download")
        for part in ("train", "validation"):
            run(p + "preprocess", part)
        for step in ("evidence", "revision", "rhythm", "compose"):
            run(p + step)
        run(p + "experiment", "select")
        if lock.read_bytes() != original:
            raise RuntimeError(
                "The original selection or numerical state was not reproduced. Stop before test."
            )
        run(p + "preprocess", "test")
        run(p + "experiment", "test")
    run(p + "statistics")
    run(p + "figure")
    run("pytest", "-q", "tests/test_physionet_mi.py")


if __name__ == "__main__":
    main()
