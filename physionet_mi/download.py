"""Resumable official EEGMMIDB v1 mirror. Only the audit enters Git."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse, hashlib, json, threading, time, requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".local"
OUT = ROOT / "physionet_mi/results"
ORIGIN = "https://physionet.org/files/eegmmidb/1.0.0/"
MIRROR = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/"
MANIFEST = "7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208"
tls = threading.local()


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name, expected):
    path = CACHE / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and digest(path) == expected:
        return path.stat().st_size
    if not hasattr(tls, "http"):
        tls.http = requests.Session()
    partial = path.with_name(path.name + ".part")
    for attempt in range(6):
        base = ORIGIN if name == "SHA256SUMS.txt" or attempt >= 3 else MIRROR
        offset = partial.stat().st_size if partial.exists() else 0
        if offset and digest(partial) == expected:
            partial.replace(path)
            return offset
        try:
            h = {"Range": f"bytes={offset}-"} if offset else {}
            with tls.http.get(
                base + name, headers=h, timeout=(12, 55), stream=True
            ) as resp:
                if resp.status_code == 416:
                    partial.write_bytes(b"")
                    raise ValueError("partial exceeds resource")
                resp.raise_for_status()
                append = resp.status_code == 206 and offset > 0
                if append and not resp.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError("unexpected byte range")
                with partial.open("ab" if append else "wb") as stream:
                    for chunk in resp.iter_content(65536):
                        stream.write(chunk)
            if digest(partial) != expected:
                partial.write_bytes(b"")
                raise ValueError("checksum mismatch")
            partial.replace(path)
            return path.stat().st_size
        except (requests.RequestException, OSError, ValueError):
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def manifest():
    fetch("SHA256SUMS.txt", MANIFEST)
    files = {
        p: h
        for h, p in (
            ln.split() for ln in (CACHE / "SHA256SUMS.txt").read_text().splitlines()
        )
    }
    expected = {
        f"S{i:03}/S{i:03}R{r:02}.edf{s}"
        for i in range(1, 110)
        for r in range(1, 15)
        for s in ("", ".event")
    }
    assert len(files) == 3058 and expected.issubset(files)
    return files


def main(workers):
    hashes = manifest()

    def priority(name):
        if not name.endswith(".edf"):
            return 2
        return 0 if int(name[-6:-4]) in (4, 6, 8, 10, 12, 14) else 1

    errors = []
    nbytes = 0
    now = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(fetch, n, hashes[n]): n for n in sorted(hashes, key=priority)
        }
        for i, f in enumerate(as_completed(futures), 1):
            try:
                nbytes += f.result()
            except Exception as e:
                errors.append(futures[f])
                print("failed", futures[f], e, flush=True)
            if i % 50 == 0:
                print(
                    f"{i}/{len(hashes)} verified {nbytes / 1e9:.3f} GB elapsed {time.monotonic() - now:.0f}s errors {len(errors)}",
                    flush=True,
                )
    if errors:
        raise RuntimeError(errors)
    audit = dict(
        source=ORIGIN,
        version="1.0.0",
        sha256sums=MANIFEST,
        files=len(hashes),
        subjects=109,
        recordings=1526,
        event_files=1526,
        ancillary=6,
        bytes=nbytes,
        checksum_errors=0,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "integrity.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args().workers)
