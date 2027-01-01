"""Select on validation, seal the complete program, then evaluate that program alone."""

import argparse, json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from .compose import leaf_scores, required, readout
from .evidence import apply
from .signals import blocks
from .revision import revised
from .rhythm import rhythms
from .preprocess import batches, OUT, save

HOME = OUT.parent
LOCK = OUT / "lock.json"
PROGRAM = OUT / "program.json"
BINARY = OUT / "weights.bin"
MODULES = [
    "preprocess",
    "signals",
    "evidence",
    "revision",
    "rhythm",
    "compose",
    "experiment",
    "download",
]
FROZEN = [HOME / (n + ".py") for n in MODULES] + [
    HOME / "protocol.md",
    HOME / "requirements.txt",
    HOME.parent / "requirements.txt",
    OUT / "menu.json",
    OUT / "train_audit.json",
    OUT / "validation_audit.json",
    OUT / "validation.csv",
    PROGRAM,
    BINARY,
]


def sha(file):
    data = file.read_bytes()
    if file.suffix != ".bin":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def checks():
    return {p.relative_to(HOME.parent).as_posix(): sha(p) for p in FROZEN}


def verify_lock():
    if not LOCK.exists() or checks() != json.loads(LOCK.read_text())["sha256"]:
        raise RuntimeError("Missing or changed model, selection or protocol")


def evidence(x, weights):
    assert x.ndim == 3 and x.shape[1:] == (64, 800)
    names = set(weights)
    z = {}
    for fn in (blocks, revised, rhythms):
        for k, v in fn(x, names).items():
            z[k] = apply(v, weights[k])
    assert set(z) == names and all(np.isfinite(v).all() for v in z.values())
    return z


def predict(x, graph, weights):
    return readout(evidence(x, weights), graph)


def materialize(name, graph, params):
    shapes = {}
    with BINARY.open("wb") as f:
        for k in required(graph):
            a = params[k].astype("<f8")
            shapes[k] = list(a.shape)
            f.write(a.tobytes())
    save(PROGRAM, dict(name=name, graph=graph, shapes=shapes))


def restore():
    p = json.loads(PROGRAM.read_text())
    buf = BINARY.read_bytes()
    states = {}
    offset = 0
    for k, shape in p["shapes"].items():
        states[k] = np.frombuffer(
            buf, dtype="<f8", count=np.prod(shape), offset=offset
        ).reshape(shape)
        offset += states[k].nbytes
    assert offset == len(buf) and sorted(states) == required(p["graph"])
    return p["graph"], states


def select():
    candidates = json.loads((OUT / "menu.json").read_text())
    params = leaf_scores(["initial", "revision", "rhythm"], "fit")
    need = {k for g in candidates.values() for k in required(g)}
    params = {k: params[k] for k in need}
    outputs = {k: [] for k in candidates}
    labels = []
    example = None
    for x, rows in batches("validation"):
        if example is None:
            example = x[:3].copy()
        labels.extend(r["label"] for r in rows)
        z = evidence(x, params)
        for name, graph in candidates.items():
            outputs[name].append(readout(z, graph))
    stats = []
    for name, s in outputs.items():
        v = np.vstack(s)
        assert v.shape == (1734, 4) and np.isfinite(v).all()
        stats.append(
            dict(
                name=name,
                views=len(required(candidates[name])),
                balanced_accuracy=balanced_accuracy_score(labels, v.argmax(1)),
            )
        )
    stats.sort(key=lambda r: (-r["balanced_accuracy"], r["views"], r["name"]))
    pd.DataFrame(stats).to_csv(OUT / "validation.csv", index=False, lineterminator="\n")
    winner = stats[0]["name"]
    materialize(winner, candidates[winner], params)
    graph, states = restore()
    # The deployed decoder sees one trial at a time, without the participant's other trials.
    expected = outputs[winner][0][: len(example)]
    for t, z in zip(example, expected):
        np.testing.assert_allclose(
            predict(t[None], graph, states)[0], z, rtol=1e-5, atol=1e-6
        )
    save(
        LOCK,
        dict(
            winner=winner,
            validation=stats[0],
            candidates=len(candidates),
            sha256=checks(),
        ),
    )
    print(stats[0], flush=True)


def test_once():
    verify_lock()
    graph, weights = restore()
    trials = []
    for x, rows in batches("test"):
        z = predict(x, graph, weights)
        assert np.isfinite(z).all()
        for row, scores in zip(rows, z):
            trials.append(
                dict(
                    **row,
                    prediction=int(scores.argmax()),
                    **{f"score_{j}": float(v) for j, v in enumerate(scores)},
                )
            )
    assert len(trials) == 1803 and len({r["subject"] for r in trials}) == 20
    verify_lock()
    pd.DataFrame(trials).to_csv(
        OUT / "predictions.csv", index=False, lineterminator="\n"
    )
    print("Scored the locked program on 1803 trials.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["select", "test", "verify"])
    phase = p.parse_args().phase
    {"select": select, "test": test_once, "verify": verify_lock}[phase]()
