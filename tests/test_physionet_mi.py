"""No raw recordings required. Archived outcomes are never used by the program constructor."""

import json
import numpy as np
import pandas as pd
import pytest
from physionet_mi.preprocess import OUT, PARTS, CHANNELS, labels
from physionet_mi.signals import MIRROR
from physionet_mi.compose import required
from physionet_mi.experiment import restore, predict, verify_lock
from physionet_mi.statistics import interval
from physionet_mi import download


def test_protocol():
    audit = json.loads((OUT / "integrity.json").read_text())
    assert (
        audit["files"] == 3058
        and audit["recordings"] == audit["event_files"] == 109 * 14
    )
    assert audit["checksum_errors"] == 0
    ids = []
    for part, n in [("train", 6300), ("validation", 1734), ("test", 1803)]:
        a = json.loads((OUT / f"{part}_audit.json").read_text())
        assert a["subjects"] == list(PARTS[part])
        ids += a["subjects"]
        assert (
            a["shape"] == [n, 64, 800]
            and sum(a["counts"]) == n
            and a["channels"] == CHANNELS
        )
        assert len(a["dropped"]) == int(part == "test")
        assert sum(a["native_hz"].values()) == 6 * len(a["subjects"])
    assert ids == list(range(1, 110))
    assert np.array_equal(MIRROR[MIRROR], np.arange(64))
    assert [labels(r, t) for r in [4, 6] for t in ("T1", "T2")] == [0, 1, 2, 3]


def test_graph_and_single_epoch():
    verify_lock()
    g, w = restore()
    candidates = json.loads((OUT / "menu.json").read_text())
    ranking = pd.read_csv(OUT / "validation.csv").sort_values(
        ["balanced_accuracy", "views", "name"], ascending=[False, True, True]
    )
    assert (
        len(ranking) == len(candidates) == 33
        and candidates[ranking.iloc[0]["name"]] == g
    )
    assert sorted(w) == required(g)
    x = np.random.default_rng(314).normal(size=(3, 64, 800)).astype("f")
    z = predict(x, g, w)
    assert z.shape == (3, 4) and np.isfinite(z).all()
    np.testing.assert_allclose(
        z, np.vstack([predict(t[None], g, w) for t in x]), rtol=1e-5, atol=1e-6
    )


def test_counts_and_uncertainty():
    d = pd.read_csv(OUT / "predictions.csv")
    sub = pd.read_csv(OUT / "subjects.csv")
    report = pd.read_csv(OUT / "overall.csv").iloc[0]
    assert sorted(d.subject.unique()) == list(range(90, 110)) and len(sub) == 20
    assert (d.label == d.prediction).sum() == report.correct == 1165
    assert len(d) == 1803 and not d.duplicated(["subject", "run", "event"]).any()
    m = np.zeros((20, 4, 4), dtype=int)
    np.add.at(m, (d.subject - 90, d.label, d.prediction), 1)
    cm = m.sum(0)
    assert np.array_equal(cm, pd.read_csv(OUT / "confusion.csv", index_col=0).values)
    assert (cm.diagonal() / cm.sum(1)).mean() == pytest.approx(report.balanced_accuracy)
    np.testing.assert_allclose(
        (m.diagonal(axis1=1, axis2=2) / m.sum(2)).mean(1), sub.balanced_accuracy
    )
    np.testing.assert_allclose(interval(m), [report.ba_ci95_low, report.ba_ci95_high])
    ref = pd.read_csv(OUT / "comparison.csv")
    assert (ref.origin == "measured").sum() == 1 and (
        ref.origin == "literature"
    ).sum() == 4
    assert ref.loc[ref.model.str.contains("MIND"), "reported_sd"].isna().all()
    assert np.allclose(
        ref.loc[ref.model.str.contains("REVE"), "reported_sd"], [0.014, 0.0052]
    )


def test_resume_and_repair(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from contextlib import nullcontext

    monkeypatch.setattr(download, "CACHE", tmp_path)
    body = b"abcdef"
    sha = hashlib.sha256(body).hexdigest()
    calls = []

    def get(url, headers, **kwargs):
        calls.append(headers)
        offset = 3 if headers else 0
        return nullcontext(
            SimpleNamespace(
                status_code=206 if offset else 200,
                headers={"Content-Range": "bytes 3-5/6"},
                raise_for_status=lambda: None,
                iter_content=lambda chunk: [body[offset:]],
            )
        )

    monkeypatch.setattr(download.tls, "http", SimpleNamespace(get=get), raising=False)
    (tmp_path / "record.part").write_bytes(body[:3])
    for _ in range(2):
        assert download.fetch("record", sha) == 6
    assert calls == [{"Range": "bytes=3-"}]
    (tmp_path / "record").write_bytes(b"corrupt")
    assert (
        download.fetch("record", sha) == 6
        and (tmp_path / "record").read_bytes() == body
    )
    assert calls[-1] == {}
