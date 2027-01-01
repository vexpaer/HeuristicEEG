"""Freeze the complete historical roster, then fill only absent test predictions."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from ..experiment import sha, LOCK
from ..preprocess import OUT, batches
from ..rounds.freeze import project, SEAL, SELECTION
from ..rounds.programs import INCUMBENT, needs, score
from .recover import HERE, EXTRA, KEYS, menus, persist, store_csv

FROZEN = HERE / "frozen.json"
FOLLOWUP = "r7_pulses_24"


def fingerprint(graph, params):
    body = json.dumps(
        graph, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    h = hashlib.sha256(body)
    for name in needs(graph):
        h.update(name.encode() + b"\0")
        h.update(params[name].astype("<f8").tobytes())
    return h.hexdigest()


def snapshot():
    early, late, params = menus()
    assert json.loads(LOCK.read_bytes())["winner"] == INCUMBENT
    assert json.loads(SELECTION.read_bytes())["winner"] == FOLLOWUP
    shapes = json.loads((HERE / "shapes.json").read_bytes())
    assert not params.keys() & shapes.keys()
    buf = EXTRA.read_bytes()
    offset = 0
    for k, shape in shapes.items():
        a = np.frombuffer(buf, dtype="<f8", count=np.prod(shape), offset=offset)
        params[k] = a.reshape(shape)
        offset += a.nbytes
    assert offset == len(buf)
    graphs = early | late
    assert set(params) == {k for g in graphs.values() for k in needs(g)}
    prints = {k: fingerprint(g, params) for k, g in graphs.items()}
    assert len(set(prints.values())) == len(graphs) == 50
    paths = [
        LOCK,
        SEAL,
        SELECTION,
        OUT / "test_audit.json",
        OUT / "predictions.csv",
        OUT / "construction.json",
        OUT / "overall.csv",
        OUT / "subjects.csv",
        *[
            HERE / n
            for n in [
                "protocol.md",
                "recover.py",
                "evaluate.py",
                "nested.csv",
                "validation.csv",
                "shapes.json",
                "early_weights.bin",
            ]
        ],
    ]
    record = dict(
        analysis="retrospective test analysis",
        test_selection=False,
        baseline_revision="4058afa131255ca807e8cc31c6d152397786fdbd",
        early=list(early),
        continuation=list(late),
        historical_selections=[INCUMBENT, FOLLOWUP],
        program_sha256=prints,
        reuse_test=[INCUMBENT],
        predict_test=[k for k in graphs if k != INCUMBENT],
        inputs={p.relative_to(HERE.parents[1]).as_posix(): sha(p) for p in paths},
    )
    return record, graphs, params


def verify():
    data, graphs, weights = snapshot()
    if json.loads(FROZEN.read_bytes()) != data:
        raise RuntimeError(
            "Historical roster, decoder, coefficients or provenance changed"
        )
    return data, graphs, weights


def freeze():
    data, _, _ = snapshot()
    persist(FROZEN, (json.dumps(data, indent=2) + "\n").encode())
    verify()
    print("51 entries, 50 distinct program hashes, 1 archival test column, 49 to fill")


def run():
    record, graphs, params = verify()
    roster = record["predict_test"]
    reference = pd.read_csv(OUT / "predictions.csv")
    frames = []
    for x, rows in batches("test"):
        df = pd.DataFrame(rows)[KEYS]
        z = project(x, params)
        for k in roster:
            a = score(z, graphs[k])
            assert a.shape == (len(df), 4) and np.isfinite(a).all()
            df[k] = a.argmax(1)
        frames.append(df)
        print(
            "Completed S%03d" % rows[0]["subject"],
            "trials",
            sum(map(len, frames)),
            flush=True,
        )
    out = pd.concat(frames, ignore_index=True)
    assert len(out) == 1803 and len(roster) == 49
    pd.testing.assert_frame_equal(reference[KEYS], out[KEYS])
    verify()
    store_csv("test.csv", out)
    print("Retrospective test analysis complete. No selection performed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["freeze", "verify", "score"])
    {"freeze": freeze, "verify": verify, "score": run}[p.parse_args().phase]()
