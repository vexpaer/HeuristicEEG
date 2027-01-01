"""Recreate reported validation statistics, optionally rebuilding the sealed menu."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(*args):
    print(">", *args, flush=True)
    subprocess.run(
        [sys.executable, "-u", "-m", *args],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--full",
        action="store_true",
        help="needs verified raw train and validation EDF files",
    )
    mode.add_argument(
        "--validate",
        action="store_true",
        help="needs only preprocessed validation windows",
    )
    args = p.parse_args()
    for var in [
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[var] = "1"
    os.environ["PYTHONUTF8"] = "1"
    mi = "physionet_mi."
    package = mi + "rounds."
    if args.full:
        for split in ["train", "validation"]:
            run(mi + "preprocess", split)
        for step in ["evidence", "revision", "rhythm"]:
            run(mi + step)
        run(package + "diagnose")
        branches = ["background", "jumps", "motor", "pulses"]
        for name in branches:
            run(package + "bank", name)
        run(package + "inner", "initial", "revision", "rhythm", *branches)
        run(package + "study", "nested")
        run(package + "freeze")
    if args.full or args.validate:
        run(package + "validate")
    run(package + "report")
    run(package + "figure")
    run("pytest", "-q", "tests/test_development.py")


if __name__ == "__main__":
    main()
