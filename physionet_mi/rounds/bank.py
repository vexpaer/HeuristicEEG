"""Training-only primitive evaluation. No data-dependent choices outside S001–070."""

from pathlib import Path
import argparse
import json
import numpy as np

from ..compose import leaf_scores, readout
from ..experiment import restore, verify_lock
from ..evidence import train_data, crossfit, assess, C, ba
from ..preprocess import LOCAL, batches, save, PARTS, OUT
from .background import background
from .jumps import jumps
from .motor import motor
from .pulses import pulses

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
CACHE = LOCAL / "rounds"
OLD = ("initial", "revision", "rhythm")
BANK = {"background": background, "jumps": jumps, "motor": motor, "pulses": pulses}


def load_bank(names, kind):
    z = leaf_scores(OLD, kind)
    for name in names:
        with np.load(CACHE / (name + "_" + kind + ".npz")) as f:
            assert z.keys().isdisjoint(f.files)
            z.update({k: f[k] for k in f.files})
    return z


def baseline(y):
    verify_lock()
    graph, states = restore()
    all_states = leaf_scores(OLD, "fit")
    for k in states:
        np.testing.assert_array_equal(states[k], all_states[k])
    old = readout(leaf_scores(OLD, "oof"), graph)
    assert np.isclose(
        ba(y, old.argmax(1)),
        json.loads((OUT / "construction.json").read_text())["integrated_24_contrast"][
            "ba"
        ],
    )
    return old


def record(name):
    y, people = train_data()
    old = baseline(y)
    dest = CACHE / name
    dest.mkdir(exist_ok=True, parents=True)
    for x, rows in batches("train"):
        i = rows[0]["subject"]
        assert i in PARTS["train"] and all(r["subject"] == i for r in rows)
        assert [r["label"] for r in rows] == y[people == i].tolist()
        views = BANK[name](x)
        assert all(np.isfinite(v).all() for v in views.values())
        np.savez(dest / f"{i}.npz", **views)
        if i % 20 == 0:
            print(name, i, flush=True)
    oof, fit, diagnostics = {}, {}, {}
    # Error recovery uses a fixed small addition to the incumbent scores.
    for k in views:
        parts = []
        for i in PARTS["train"]:
            with np.load(dest / f"{i}.npz") as file:
                parts.append(file[k])
        a = np.vstack(parts)
        z, fit[k] = crossfit(a, y, people)
        oof[k] = z
        alt = old + 0.05 * (np.tanh(z) @ C.T)
        before, after = old.argmax(1) == y, alt.argmax(1) == y
        diagnostics[k] = dict(
            width=a.shape[1],
            **assess(y, z),
            fixed=int((~before & after).sum()),
            lost=int((before & ~after).sum()),
        )
        print(k, *[round(v, 4) for v in diagnostics[k].values()], flush=True)
    for kind, data in [("oof", oof), ("fit", fit)]:
        np.savez(CACHE / (name + "_" + kind + ".npz"), **data)
    save(RESULTS / (name + ".json"), diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=BANK)
    record(parser.parse_args().branch)
