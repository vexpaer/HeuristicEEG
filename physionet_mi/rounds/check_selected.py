"""Verify deployment inference against every released prediction on validation."""

import json
import numpy as np
import pandas as pd

from ..preprocess import batches
from .bank import RESULTS
from .freeze import decoder, SELECTION


def check():
    infer = decoder()
    selected = json.loads(SELECTION.read_text())["winner"]
    expected = pd.read_csv(RESULTS / "validation.csv")
    n = 0
    for x, events in batches("validation"):
        block = expected.iloc[n : n + len(x)]
        assert block[list(events[0])].to_dict("records") == events
        raw = infer(x)
        np.testing.assert_array_equal(raw.argmax(1), block[selected])
        np.testing.assert_allclose(infer(x[:1]), raw[:1], atol=1e-6, rtol=1e-5)
        n += len(x)
        print(events[0]["subject"], n, flush=True)
    assert n == len(expected) == 1734
    print(selected, n, "validation predictions verified")


if __name__ == "__main__":
    check()
