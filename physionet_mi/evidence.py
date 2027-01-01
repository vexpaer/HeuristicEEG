"""Fit local evidence on train only. Cross-fit all construction feedback by participant."""

import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.metrics import balanced_accuracy_score as ba
from .preprocess import LOCAL, OUT, PARTS, batches, save
from .signals import blocks

# Three orthogonal contrasts on the four class indicators.
C = np.array([[1.0, 0, 1], [-1, 0, 1], [0, 1, -1], [0, -1, -1]]) / np.array(
    [np.sqrt(2), np.sqrt(2), 2.0]
)
AXES = ("hands", "bilateral", "family")


def train_data():
    rows = [
        r
        for i in PARTS["train"]
        for r in json.loads((LOCAL / "train" / f"S{i:03}.json").read_text())["trials"]
    ]
    y = np.array([r["label"] for r in rows])
    people = np.array([r["subject"] for r in rows])
    assert len(y) == 6300 and np.array_equal(people, np.repeat(np.arange(1, 71), 90))
    return y, people


def cache_views():
    dest = LOCAL / "train_views"
    dest.mkdir(exist_ok=True, parents=True)
    for x, rows in batches("train"):
        views = blocks(x)
        np.savez(dest / f"{rows[0]['subject']}.npz", **views)


def fit(x, y):
    """Closed-form shrinkage decoder. Inputs are participant-balanced by construction."""
    x = np.asarray(x, dtype=float)
    m = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x - m) / scale
    target = C[y]
    # Condition on person during construction only. Retain half the nuisance variance.
    grouped = z.reshape(-1, 90, z.shape[1])
    centered = grouped - 0.5 * grouped.mean(1, keepdims=True)
    r = centered.reshape(z.shape)
    A = r.T @ r + np.eye(z.shape[1]) * 0.12 * len(x)
    w = solve(A, r.T @ target, assume_a="pos", check_finite=False)
    # Comparable units across primitives, using only this training subset.
    w = w / ((z @ w).std(0).clip(1e-7) * scale[:, None])
    return np.vstack([w, -m @ w])


def apply(x, state):
    return x @ state[:-1] + state[-1]


def crossfit(x, y, people):
    z = np.empty((len(x), 3))
    fold = (people - 1) % 5
    for f in range(5):
        v = fold == f
        z[v] = apply(x[v], fit(x[~v], y[~v]))
    return z, fit(x, y)


def assess(y, z):
    decisions = z @ C.T
    acc = []
    for i in range(3):
        t = C[y, i]
        acc.append(ba(t[t != 0] > 0, z[t != 0, i] > 0))
    return dict(ba=ba(y, decisions.argmax(1)), **dict(zip(AXES, acc)))


def construct(path="train_views", suffix="initial"):
    y, people = train_data()
    files = [
        np.load(LOCAL / path / f"{i}.npz", allow_pickle=False) for i in PARTS["train"]
    ]
    scores = {}
    states = {}
    results = {}
    for k in files[0].files:
        x = np.concatenate([f[k] for f in files])
        scores[k], states[k] = crossfit(x, y, people)
        results[k] = assess(y, scores[k])
        print(k, *[round(float(v), 4) for v in results[k].values()], flush=True)
    for f in files:
        f.close()
    np.savez(LOCAL / f"{suffix}_oof.npz", **scores)
    np.savez(LOCAL / f"{suffix}_fit.npz", **states)
    save(OUT / f"{suffix}_feedback.json", results)


if __name__ == "__main__":
    cache_views()
    construct()
