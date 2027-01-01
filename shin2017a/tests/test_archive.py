"""Integrity checks for the locked experiment. Never optimize against these outcomes."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from data import read, SPLIT
from search import ordering, CAPS, metrics
from grammar import source
from decode import decode


def test_validation_archive():
    for i, f in enumerate(read(SPLIT)["folds"]):
        for arm in ["evolution", "random"]:
            d = Path(f"results/fold{i}") / arm
            v = pd.read_csv(d / "validation.csv.gz")
            assert set(v.trial_id.str[:3]) == set(f["validation"])
            assert len(v) == v.trial_id.nunique() == 180
            log = read(d / "programs.json")
            assert len(log) == len({tuple(r["atoms"]) for r in log}) == 128
            assert [len(r["atoms"]) for r in log] == [1] * 48 + [2] * 40 + [3] * 40
            binary = (d / "states.bin").read_bytes()
            offset = 0
            for j, r in enumerate(log):
                code = source(r["atoms"]).encode()
                end = offset + r["parameters"]
                assert (
                    r["sha256"] == hashlib.sha256(code + binary[offset:end]).hexdigest()
                )
                assert len(code) + end - offset == r["bytes"]
                offset = end
                assert all(p < j for p in r["parents"])
                if j >= 48:
                    assert set(r["atoms"]) == {
                        k for p in r["parents"] for k in log[p]["atoms"]
                    }
                assert (
                    abs(r["ba"] - metrics(v.label.values, v[str(j)].values)["ba"])
                    < 1e-12
                )
            assert offset == len(binary)
            for name, j in read(d / "winners.json").items():
                assert (
                    j
                    == min((r for r in log if r["bytes"] <= CAPS[name]), key=ordering)[
                        "id"
                    ]
                )
                if arm == "random" and name != "HL":
                    continue
                model = Path(f"models/fold{i}") / (
                    name if arm == "evolution" else "Random"
                )
                raw = (model / "predict.py").read_bytes() + (
                    model / "weights.bin"
                ).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == log[j]["sha256"]
                assert len(raw) <= CAPS[name]


def test_frozen_outputs():
    # Historical accuracy regression oracle, not a model selection criterion.
    expected = dict(
        HL=0.6745555555555556,
        HL5=0.6945555555555556,
        HL1=0.6477777777777778,
        HL20=0.6745555555555556,
        Random=0.6483333333333333,
        eegnex=0.6732222222222222,
    )
    scores = pd.read_csv("results/summary.csv").set_index(["protocol", "method"])
    for m, acc in expected.items():
        assert scores.loc[("across", m), "accuracy"] == pytest.approx(acc, abs=1e-12)
    external = pd.read_csv("results/external.csv")
    assert external.subject.nunique() == 105 and len(external) == 4725
    assert int((external.label == external.prediction).sum()) == 2922
    for i, f in enumerate(read(SPLIT)["folds"]):
        df = pd.read_csv(f"results/fold{i}/predictions.csv")
        assert set(df.subject) == set(f["test"])
        assert df.groupby("trial_id").label.nunique().max() == 1
        across = df[df.protocol == "across"]
        assert across.groupby("method").trial_id.nunique().eq(60 * len(f["test"])).all()
        for m in ["HL", "HL1", "HL5", "HL20", "Random", "CSP-LDA", "FBCSP", "LogMDM"]:
            assert np.isfinite(
                decode(
                    f"models/fold{i}/{m}",
                    np.random.default_rng(42).normal(size=(30, 2800)),
                )
            )
        for m, r in read(f"results/fold{i}/references.json").items():
            d = across[across.method == m]
            assert (d.prediction == d.label).mean() == pytest.approx(
                r["metrics"]["accuracy"]
            )
        for group in ["within", "run"]:
            p = df[(df.protocol == group) & (df.method == "HL")]
            assert set(p.trial_id).issubset(set(across.trial_id))
            idx = p.trial_id.str[-2:].astype(int)
            assert (
                (idx > 12).all()
                if group == "within"
                else p.trial_id.str.contains("r05:").all()
            )


def test_independent_manual():
    for stage, count in [("r1", 39), ("r2", 32), ("r3", 32)]:
        d = Path("results/manual") / stage
        v = pd.read_csv(d / "validation.csv.gz")
        assert set(v.trial_id.str[:3]) == {"S02", "S05", "S09"}
        assert len(read(d / "programs.json")) == count
    winner = read("results/manual/r2/programs.json")[17]
    assert winner["by_subject"] == [51, 45, 58]
    assert winner["bytes"] == 2232
    assert winner["atoms"][-1] == "b_recovery"
    assert not any(Path(f"models/fold{i}/Manual").exists() for i in range(1, 5))
