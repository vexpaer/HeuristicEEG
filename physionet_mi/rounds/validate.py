"""Run every sealed candidate on S071–089 together. No testing phase."""

import json
import numpy as np
import pandas as pd

from ..preprocess import batches, save, OUT
from ..evidence import ba
from ..experiment import predict, restore
from .bank import RESULTS
from .freeze import load, project, verify, SELECTION, selection_hashes
from .programs import score, needs, INCUMBENT


def rank(df, programs):
    rows = [
        dict(
            program=name,
            views=len(needs(g)),
            balanced_accuracy=ba(df.label, df[name]),
            accuracy=float((df.label == df[name]).mean()),
        )
        for name, g in programs.items()
    ]
    return pd.DataFrame(rows).sort_values(
        ["balanced_accuracy", "views", "program"],
        ascending=[False, True, True],
        ignore_index=True,
    )


def select():
    programs, states = load()
    old, w = restore()
    rows = []
    for x, events in batches("validation"):
        z = project(x, states)
        outputs = {k: score(z, g) for k, g in programs.items()}
        if not rows:
            np.testing.assert_allclose(
                outputs[INCUMBENT][:3], predict(x[:3], old, w), rtol=1e-5, atol=1e-6
            )
            single = project(x[:1], states)
            for k, g in programs.items():
                np.testing.assert_allclose(
                    score(single, g), outputs[k][:1], rtol=1e-5, atol=1e-6
                )
        assert all(
            a.shape == (len(events), 4) and np.isfinite(a).all()
            for a in outputs.values()
        )
        for i, event in enumerate(events):
            rows.append(
                dict(**event, **{k: int(a[i].argmax()) for k, a in outputs.items()})
            )
    verify()
    df = pd.DataFrame(rows)
    assert len(df) == 1734 and sorted(df.subject.unique()) == list(range(71, 90))
    assert not df.duplicated(["subject", "run", "event"]).any()
    old_ba = (
        pd.read_csv(OUT / "validation.csv")
        .set_index("name")
        .loc[INCUMBENT, "balanced_accuracy"]
    )
    np.testing.assert_allclose(ba(df.label, df[INCUMBENT]), old_ba, atol=1e-12)
    ranking = rank(df, programs)
    for file, frame in [("validation", df), ("ranking", ranking)]:
        path = RESULTS / (file + ".csv")
        data = frame.to_csv(index=False, lineterminator="\n").encode()
        if SELECTION.exists():
            if path.read_bytes().replace(b"\r\n", b"\n") != data:
                raise RuntimeError("Different validation replay")
        else:
            path.write_bytes(data)
    record = dict(
        winner=ranking.iloc[0].program,
        partition="validation",
        trials=len(df),
        sha256=selection_hashes(),
    )
    if SELECTION.exists():
        assert record == json.loads(SELECTION.read_text())
    else:
        save(SELECTION, record)
    print(ranking.to_string(index=False))


if __name__ == "__main__":
    select()
