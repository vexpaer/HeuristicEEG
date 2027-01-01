from pathlib import Path
import numpy as np
import grammar as g
import classics as c
import search as s
from data import SPLIT, read
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score


def test_protocol():
    d = read(SPLIT)
    assert len(d["references"]) == 7 and len(d["channels"]) == 30
    for f in d["folds"]:
        assert sorted(sum(f.values(), [])) == list(d["subjects"])
    assert sorted(sum([f["test"] for f in d["folds"]], [])) == list(d["subjects"])
    assert d["folds"][0]["test"] == ["S01", "S06", "S11", "S16", "S21", "S26"]


def test_metrics():
    y = np.array([0, 0, 1, 1, 0])
    z = np.array([0, 0, -1, 4, 0.1])
    r = s.metrics(y, z)
    assert np.allclose(
        [r["accuracy"], r["ba"], r["auc"], r["f1"]],
        [
            (y == (z > 0)).mean(),
            balanced_accuracy_score(y, z > 0),
            roc_auc_score(y, z),
            f1_score(y, z > 0, average="macro"),
        ],
    )


def test_all_programs(tmp_path):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(24, 30, 2800)).astype("f")
    t = np.arange(24) % 2
    X = g.extract(x, s.BASE)
    train = {k: v[:16] for k, v in X.items()}, t[:16], list(range(16))
    val = {k: v[16:] for k, v in X.items()}, t[16:], list(range(16, 24))
    for arm in ["random", "evolution"]:
        history, winners = s.run(train, val, 0, arm, tmp_path)
        assert len(history) == 128
        for row in history:
            assert all(p < row["id"] for p in row["parents"])
            r, code, w = s.recover(tmp_path, row["id"])
            z = g.compile_source(code)["score"](x[-1], w)
            assert np.allclose(z, s.design(X, r["atoms"])[-1] @ w[:-1] + w[-1])
            assert np.isfinite(z)
        for cap, num in winners.items():
            assert history[num]["bytes"] <= s.CAPS[cap]
    a = np.stack([c.covariance(k) for k in x])
    for method in c.METHODS:
        hp, _ = c.select(a[:16], t[:16], a[16:], t[16:], method)
        state = c.train(a[:16], t[:16], method, hp)
        batched = c.predict(a[16:], method, hp, state)
        assert np.isfinite(batched).all()
        assert np.allclose(batched[-1], c.predict(a[-1:], method, hp, state))
