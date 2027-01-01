"""Run the locked pipeline in a clean checkout. Use --report for saved predictions only."""

from pathlib import Path
import os, sys, subprocess, argparse


def step(*args):
    print(">", *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="store_true",
        help="recompute statistics and figures from archived records",
    )
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["PYTHONUTF8"] = "1"
    if not args.report:
        Path(".local").mkdir(exist_ok=True)
        step("data.py")
        step("fetch_external.py")
        step("-c", "import search;search.develop(0)")
        for program in ("diagnose", "manual", "refine", "compact"):
            step(program + ".py")
        step(
            "-c", "import search; [search.develop(i) and print(i) for i in range(1,5)]"
        )
        step("external.py")
        step("profile_models.py")
        step("evaluate.py")
    step("analyze.py")
    step("figures.py")
    step("-m", "pytest", "-q")
