"""Fetch only public imagined left/right runs. Verify against PhysioNet."""

from pathlib import Path
import hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://physionet.org/files/eegmmidb/1.0.0/"
HERE = Path(".local")


def fetch(rel, sha=None):
    target = HERE / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or (
        sha and hashlib.sha256(target.read_bytes()).hexdigest() != sha
    ):
        part = target.with_suffix(".part")
        url = (
            BASE
            if not sha
            else "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/"
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "65",
                "-o",
                str(part),
                url + rel,
            ],
            check=True,
        )
        if sha and hashlib.sha256(part.read_bytes()).hexdigest() != sha:
            raise ValueError(rel)
        part.replace(target)
    return target


def checksums():
    hashes = {
        p: h
        for h, p in (
            l.split() for l in fetch("SHA256SUMS.txt").read_text().splitlines()
        )
    }
    return {
        p: hashes[p]
        for i in range(1, 110)
        for r in (4, 8, 12)
        for p in [f"S{i:03}/S{i:03}R{r:02}.edf"]
    }


if __name__ == "__main__":
    failed = []
    with ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(fetch, p, h) for p, h in checksums().items()]
        for i, f in enumerate(as_completed(jobs), 1):
            if f.exception():
                failed.append(str(f.exception()))
            if i % 20 == 0:
                print(i, len(failed), flush=True)
    if failed:
        raise RuntimeError(failed)
    print("verified", len(jobs))
