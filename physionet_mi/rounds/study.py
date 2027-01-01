"""Record nested diagnostic predictions on the 70 development subjects."""

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from ..evidence import ba, train_data
from ..preprocess import save
from .bank import RESULTS, load_bank, BANK, baseline
from .inner import outer_data
from .programs import build, score, INCUMBENT, needs


def diagnostics(y, outputs, people, name):
    summary = {}
    predictions = dict(subject=people, label=y)
    ref = outputs[INCUMBENT].argmax(1)
    for k, a in outputs.items():
        assert a.shape == (len(y), 4) and np.isfinite(a).all()
        p = a.argmax(1)
        predictions[k] = p
        summary[k] = dict(
            ba=ba(y, p),
            family=ba(y // 2, p // 2),
            recovered=int(((ref != y) & (p == y)).sum()),
            lost=int(((ref == y) & (p != y)).sum()),
            confusion=confusion_matrix(y, p).tolist(),
        )
        print(k, *(round(v, 5) for v in list(summary[k].values())[:4]), flush=True)
    save(RESULTS / f"{name}.json", summary)
    pd.DataFrame(predictions).to_csv(
        RESULTS / f"{name}.csv", index=False, lineterminator="\n"
    )


def construct():
    y, people = train_data()
    z = load_bank(BANK, "oof")
    menu = build(z, y, people)
    outputs = {k: score(z, g) for k, g in menu.items()}
    np.testing.assert_allclose(outputs[INCUMBENT], baseline(y), atol=1e-10)
    diagnostics(y, outputs, people, "fitted")
    print({k: len(needs(g)) for k, g in menu.items()})
    return menu


def nested():
    y, people = train_data()
    outputs = {}
    seen = np.zeros(len(y), int)
    for yt, st, train, held, held_z in outer_data(BANK):
        print("Outer holdout:", people[held][::90], flush=True)
        assert not np.intersect1d(st, people[held]).size
        seen[held] += 1
        models = build(train, yt, st)
        for k, g in models.items():
            outputs.setdefault(k, np.full((len(y), 4), np.nan))[held] = score(held_z, g)
    assert np.all(seen == 1)
    diagnostics(y, outputs, people, "nested")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["construct", "nested"])
    {"construct": construct, "nested": nested}[p.parse_args().phase]()
