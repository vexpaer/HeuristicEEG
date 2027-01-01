"""Aggregate the same trial counts for every program. No fit or model selection."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from ..preprocess import OUT, PARTS
from ..rounds.bank import RESULTS
from ..rounds.programs import INCUMBENT
from ..statistics import metrics
from .recover import HERE, KEYS, COLUMNS

SPLITS = {"nested": "train", "validation": "validation", "test": "test"}


def columns_for(split, names):
    """Join disjoint prediction columns by verified trial order, including the legacy baseline."""
    added = HERE / (split + ".csv")
    if split == "test":
        keys = KEYS
        archive = OUT / "predictions.csv"
        old = pd.read_csv(archive)[KEYS + ["prediction"]].rename(
            columns={"prediction": INCUMBENT}
        )
    else:
        keys = COLUMNS if split == "nested" else KEYS
        archive = RESULTS / (split + ".csv")
        old = pd.read_csv(archive)
    new = pd.read_csv(added)
    pd.testing.assert_frame_equal(old[keys], new[keys])
    if split != "nested":
        assert not old.duplicated(["subject", "run", "event"]).any()
    data = pd.concat([old, new.drop(columns=keys)], axis=1, verify_integrity=True)
    assert set(data.columns) == set(keys) | set(names)
    assert np.isin(data[["label", *names]].values, [0, 1, 2, 3]).all()
    audit = json.loads((OUT / (SPLITS[split] + "_audit.json")).read_bytes())
    assert (
        audit["subjects"] == list(PARTS[SPLITS[split]]) == list(data.subject.unique())
    )
    assert np.bincount(data.label).tolist() == audit["counts"]
    assert len(data) == audit["shape"][0]
    if split == "nested":
        assert np.array_equal(data.subject, np.repeat(np.arange(1, 71), 90))
    sources = {}
    for k in names:
        source = archive if k in old else added
        field = "prediction" if split == "test" and k == INCUMBENT else k
        sources[k] = source.relative_to(HERE.parents[1]).as_posix() + "#" + field
    return data, sources


def measure(cm):
    """4 x 4 count matrix, rows true, columns predicted. All four labels occur."""
    tp = cm.diagonal()
    support, voted = cm.sum(1), cm.sum(0)
    assert np.all(support > 0)
    n = int(support.sum())
    hit = int(tp.sum())
    recall = tp / support
    f1 = 2 * tp / (support + voted)
    chance = int(support @ voted)
    family = cm.reshape(2, 2, 2, 2).sum(axis=(1, 3))
    return dict(
        trials=n,
        correct=hit,
        balanced_accuracy=float(recall.mean()),
        accuracy=hit / n,
        macro_f1=float(f1.mean()),
        weighted_f1=float(support @ f1 / n),
        cohen_kappa=(hit * n - chance) / (n * n - chance),
        **{f"recall_{i}": float(x) for i, x in enumerate(recall)},
        family_balanced_accuracy=float((family.diagonal() / family.sum(1)).mean()),
    )


@lru_cache(None)
def resampling(n):
    # Weights reproduce the historical participant bootstrap without a large 4-D array.
    draws = np.random.default_rng(42).integers(0, n, size=(20000, n))
    w = np.zeros((len(draws), n), int)
    np.add.at(w, (np.arange(len(draws))[:, None], draws), 1)
    return w.astype(float)


def summarize(df, name):
    people, ids = np.unique(df.subject, return_inverse=True)
    cm = np.zeros((len(people), 4, 4), dtype=np.int64)
    np.add.at(cm, (ids, df.label, df[name]), 1)
    overall = measure(cm.sum(0))
    ref = metrics(df.assign(prediction=df[name]))
    np.testing.assert_allclose(
        [overall[k] for k in ref], list(ref.values()), rtol=0, atol=1e-14
    )
    per_subject = []
    for s, mat in zip(people, cm):
        cells = {f"cm_{a}{b}": int(mat[a, b]) for a, b in np.ndindex(4, 4)}
        per_subject.append(dict(subject_id=int(s), **measure(mat), **cells))
    v = np.array([t["balanced_accuracy"] for t in per_subject])
    w = resampling(len(people))
    ratio = (w @ cm.diagonal(axis1=1, axis2=2)) / (w @ cm.sum(2))
    lo, hi = np.quantile(ratio.mean(1), [0.025, 0.975])
    overall.update(
        subjects=len(people),
        mean_subject_ba=v.mean(),
        subject_ba_sd=v.std(ddof=1),
        ba_ci95_low=lo,
        ba_ci95_high=hi,
    )
    return overall, per_subject, cm.sum(0)


def collect(graphs):
    output, people, source = {}, {}, {}
    for split in SPLITS:
        data, source[split] = columns_for(split, list(graphs))
        output[split], people[split] = {}, {}
        if split == "nested":
            old = json.loads((RESULTS / "nested.json").read_bytes())
        for name in graphs:
            row, personal, cm = summarize(data, name)
            if split == "nested" and name in old:
                assert cm.tolist() == old[name]["confusion"]
                np.testing.assert_allclose(
                    row["balanced_accuracy"], old[name]["ba"], atol=1e-14, rtol=0
                )
                row["balanced_accuracy"] = old[name]["ba"]
            output[split][name] = row
            people[split][name] = personal
    return output, people, source
