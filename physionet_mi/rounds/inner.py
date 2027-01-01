"""Cross-fit the program builder itself, using symmetry between held-out fold pairs."""

from itertools import combinations
import argparse
import numpy as np

from ..evidence import train_data, fit, apply
from ..preprocess import LOCAL, PARTS
from .bank import OLD, BANK, CACHE, load_bank

DIRECTORIES = dict(zip(OLD, ("train_views", "revision", "rhythm")))


def folds(people):
    f = (people - 1) % 5
    for outer, inner in combinations(range(5), 2):
        outside = (f == outer) | (f == inner)
        yield outer, inner, ~outside, f == outer, f == inner


def build(branch):
    y, people = train_data()
    folder = LOCAL / DIRECTORIES[branch] if branch in OLD else CACHE / branch
    files = [np.load(folder / f"{s}.npz", allow_pickle=False) for s in PARTS["train"]]
    try:
        held = {i: {} for i in range(5)}
        expected = load_bank([] if branch in OLD else [branch], "fit")
        for j, k in enumerate(files[0].files):
            x = np.concatenate([f[k] for f in files])
            # Check the cached training views against the full saved coefficients.
            np.testing.assert_array_equal(fit(x, y), expected[k])
            z = np.full((5, len(y), 3), np.nan)
            for a, b, use, ma, mb in folds(people):
                w = fit(x[use], y[use])
                z[a, mb] = apply(x[mb], w)
                z[b, ma] = apply(x[ma], w)
            for i in held:
                held[i][k] = z[i, (people - 1) % 5 != i]
                assert np.isfinite(held[i][k]).all()
            if j % 5 == 0:
                print(branch, j, k, flush=True)
        for i, d in held.items():
            np.savez(CACHE / f"outer{i}_{branch}.npz", **d)
    finally:
        for f in files:
            f.close()


def outer_data(branches):
    y, s = train_data()
    z = load_bank(branches, "oof")
    for i in range(5):
        hold = (s - 1) % 5 == i
        train = {}
        for branch in (*OLD, *branches):
            with np.load(CACHE / f"outer{i}_{branch}.npz") as f:
                train.update({k: f[k] for k in f.files})
        assert train.keys() == z.keys()
        yield y[~hold], s[~hold], train, hold, {k: a[hold] for k, a in z.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("branches", nargs="+", choices=(*OLD, *BANK))
    for branch in p.parse_args().branches:
        build(branch)
