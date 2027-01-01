"""Tests for the continuation. No EEG or previous test predictions needed."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

from physionet_mi.rounds.bank import RESULTS, BANK
from physionet_mi.rounds.freeze import decoder, load, project, SELECTION
from physionet_mi.rounds.inner import folds
from physionet_mi.rounds.programs import INCUMBENT, needs, score
from physionet_mi.rounds.report import bootstrap
from physionet_mi.rounds.validate import rank

WINNER = "r7_pulses_24"


def test_nested_people_disjoint():
    people = np.repeat(np.arange(1, 71), 90)
    pairs = list(folds(people))
    assert len(pairs) == 10
    assignments = np.zeros((5, len(people)), int)
    for outer, inner, use, a, b in pairs:
        assert np.all(use.astype(int) + a + b == 1)
        assert [len(np.unique(people[m])) for m in [use, a, b]] == [42, 14, 14]
        assert not set(people[use]).intersection(people[a | b])
        assignments[outer, b] += 1
        assignments[inner, a] += 1
    assert np.array_equal(assignments, np.arange(5)[:, None] != (people - 1) % 5)


def test_seal_and_rank():
    programs, params = load()
    assert len(programs) == 18 and len(params) == 104
    assert len(needs(programs[WINNER])) == 47
    assert all(k.startswith("mu_") for k in needs(programs["central"]))
    assert set(params) == {k for g in programs.values() for k in needs(g)}
    assert (
        sum(len(json.loads((RESULTS / (k + ".json")).read_text())) for k in BANK) == 47
    )
    d = pd.read_csv(RESULTS / "validation.csv")
    assert set(d.subject) == set(range(71, 90)) and len(d) == 1734
    assert not d.duplicated(["subject", "run", "event"]).any()
    ranked = rank(d, programs)
    pd.testing.assert_frame_equal(ranked, pd.read_csv(RESULTS / "ranking.csv"))
    assert (
        ranked.iloc[0].program == json.loads(SELECTION.read_text())["winner"] == WINNER
    )
    for group in ["nested", "fitted"]:
        df = pd.read_csv(RESULTS / (group + ".csv"))
        info = json.loads((RESULTS / (group + ".json")).read_text())
        assert np.array_equal(df.subject, np.repeat(np.arange(1, 71), 90))
        for k in programs:
            cm = confusion_matrix(df.label, df[k])
            assert cm.tolist() == info[k]["confusion"]
            assert (cm.diagonal() / cm.sum(1)).mean() == pytest.approx(info[k]["ba"])


def test_paired_change():
    d = pd.read_csv(RESULTS / "validation.csv")
    summary = pd.read_csv(RESULTS / "overall.csv").set_index("program")
    for key, cm, ci, delta in bootstrap(d, [INCUMBENT, WINNER]):
        r = summary.loc[key]
        np.testing.assert_allclose(ci, [r.ba_low, r.ba_high])
        np.testing.assert_allclose(delta * 100, [r.change_low_pp, r.change_high_pp])
        file = "incumbent" if key == INCUMBENT else "selected"
        np.testing.assert_array_equal(
            cm, pd.read_csv(RESULTS / f"confusion_{file}.csv", index_col=0)
        )
        assert (cm.diagonal() / cm.sum(1)).mean() == pytest.approx(r.balanced_accuracy)
    assert summary.loc[WINNER, "change_pp"] == pytest.approx(3.52249054093)
    sub = pd.read_csv(RESULTS / "subjects.csv")
    for k in ["old", "new"]:
        name = WINNER if k == "new" else INCUMBENT
        for row in sub.itertuples():
            t = d[d.subject == row.subject]
            m = confusion_matrix(t.label, t[name])
            assert m.trace() == getattr(row, k + "_correct")
            assert (m.diagonal() / m.sum(1)).mean() == pytest.approx(
                getattr(row, k + "_ba")
            )
    assert (sub.change_pp > 0).sum() == 15 and len(sub) == 19


def test_isolated_prediction():
    programs, w = load()
    infer = decoder()
    x = np.random.default_rng(812).normal(size=(3, 64, 800)).astype("f")
    z = project(x, w)
    expected = score(z, programs[WINNER])
    np.testing.assert_allclose(infer(x), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        np.concatenate([infer(t[None]) for t in x]), expected, rtol=1e-5, atol=1e-6
    )
    with pytest.raises(ValueError):
        infer(x[:, :, :799])
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        infer(x)
