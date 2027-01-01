"""Paired descriptive uncertainty for the selected validation model and the incumbent."""

import json
import numpy as np
import pandas as pd

from ..statistics import metrics
from ..preprocess import NAMES
from .bank import RESULTS
from .freeze import decoder, SELECTION
from .programs import INCUMBENT


def bootstrap(frame, names):
    # One participant resampling plan shared across programs and all four classes.
    participants, ids = np.unique(frame.subject, return_inverse=True)
    draws = np.random.default_rng(42).integers(
        0, len(participants), (20000, len(participants))
    )
    scores = {}
    for name in names:
        cm = np.zeros((len(participants), 4, 4), dtype=np.int64)
        np.add.at(cm, (ids, frame.label, frame[name]), 1)
        sampled = cm[draws].sum(1)
        scores[name] = (sampled.diagonal(axis1=1, axis2=2) / sampled.sum(2)).mean(1)
        yield (
            name,
            cm.sum(0),
            np.quantile(scores[name], [0.025, 0.975]),
            np.quantile(scores[name] - scores[INCUMBENT], [0.025, 0.975]),
        )


def summarize():
    decoder()
    winner = json.loads(SELECTION.read_text())["winner"]
    names = list(dict.fromkeys([INCUMBENT, winner]))
    df = pd.read_csv(RESULTS / "validation.csv")
    assert sorted(df.subject.unique()) == list(range(71, 90)) and len(df) == 1734
    rows, people = [], []
    for sid, t in df.groupby("subject"):
        rec = dict(subject=sid, trials=len(t))
        for key, name in [("old", INCUMBENT), ("new", winner)]:
            m = metrics(t.assign(prediction=t[name]))
            rec[key + "_ba"] = m["balanced_accuracy"]
            rec[key + "_correct"] = m["correct"]
        people.append(dict(**rec, change_pp=100 * (rec["new_ba"] - rec["old_ba"])))
    for name, cm, ci, change in bootstrap(df, names):
        out = metrics(df.assign(prediction=df[name]))
        ref = df[INCUMBENT] == df.label
        ok = df[name] == df.label
        rows.append(
            dict(
                partition="validation",
                program=name,
                subjects=len(people),
                **out,
                ba_low=ci[0],
                ba_high=ci[1],
                change_pp=100
                * (out["balanced_accuracy"] - (rows or [out])[0]["balanced_accuracy"]),
                change_low_pp=100 * change[0],
                change_high_pp=100 * change[1],
                gained=int((ok & ~ref).sum()),
                lost=int((~ok & ref).sum()),
            )
        )
        matrix = pd.DataFrame(cm, index=NAMES, columns=NAMES).rename_axis("true_class")
        file = "incumbent" if name == INCUMBENT else "selected"
        matrix.to_csv(RESULTS / f"confusion_{file}.csv", lineterminator="\n")
    for records, name in [(rows, "overall"), (people, "subjects")]:
        out = pd.DataFrame(records)
        print(out.to_string(index=False))
        out.to_csv(RESULTS / f"{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    summarize()
