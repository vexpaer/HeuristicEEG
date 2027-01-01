"""Check retrospective data against both source menus and every prediction column."""

from functools import lru_cache

import numpy as np
import pandas as pd

from physionet_mi.experiment import sha
from physionet_mi.retrospective.evaluate import verify, INCUMBENT, FOLLOWUP
from physionet_mi.retrospective.export import (
    DEST,
    ROOT,
    TEST,
    FILE_NAMES,
    metadata,
    read,
)
from physionet_mi.retrospective.metrics import SPLITS
from physionet_mi.preprocess import PARTS


@lru_cache(None)
def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def test_identity_and_graphs():
    manifest, graphs, _ = verify()
    line = csv(DEST / "candidate_lineage.csv")
    metrics = csv(DEST / "candidate_metrics.csv")
    assert line.candidate_id.is_unique and len(line) == 51
    assert (
        line.program_id.nunique() == line.program_sha256.nunique() == len(graphs) == 50
    )
    assert list(metrics.candidate_id) == list(line.candidate_id)
    assert set(line.loc[line.is_incumbent == 1, "program_id"]) == {INCUMBENT, FOLLOWUP}
    assert line.loc[line.is_carryover == 1, "program_id"].tolist() == [INCUMBENT]
    assert line[line.is_carryover == 0].program_id.is_unique
    assert set(line.canonical_candidate_id) == set(
        line[line.is_carryover == 0].candidate_id
    )
    assert line[line.menu == "early"].stage.value_counts().to_dict() == {
        "Original": 9,
        "Revised": 9,
        "Integrated": 9,
        "Motor-focused": 6,
    }
    for menu in ["early", "continuation"]:
        assert list(line[line.menu == menu].program_id) == manifest[menu]
    for row in line.itertuples():
        assert row.program_sha256 == manifest["program_sha256"][row.program_id]
        if isinstance(row.parent_id, str):
            ids = row.parent_id.split("|")
            assert set(ids) <= set(line.candidate_id) and row.candidate_id not in ids
            children = [graphs[x.split(":")[1]] for x in ids]
            g = graphs[row.program_id]
            if row.parent_relation == "same_program":
                assert [g] == children
            elif g["decoder"] == "blend":
                assert [g["first"], g["second"]] == children
            else:
                assert g["groups"] == children


def test_units_counts_and_coverage():
    d = csv(DEST / "subject_metrics.csv")
    a = csv(DEST / "candidate_metrics.csv")
    assert len(d) == 5559 and len(d[d.is_carryover == 0]) == 5450
    assert not d.duplicated(["candidate_id", "subject_id"]).any()
    assert not d[d.is_carryover == 0].duplicated(["program_id", "subject_id"]).any()
    assert set(d.candidate_id) == set(a.candidate_id)
    assert (d.groupby("candidate_id").size() == 109).all()
    for split, part in SPLITS.items():
        t = d[d.split == split]
        assert set(t.subject_id) == set(PARTS[part])
        assert (t.groupby("candidate_id").size() == len(PARTS[part])).all()
        if split == "nested":
            assert ((t.subject_id - 1) % 5 == t.outer_fold).all()
        else:
            assert t.outer_fold.isna().all()
        for k in [
            "balanced_accuracy",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "family_balanced_accuracy",
        ]:
            assert t[k].between(0, 1).all() and a[split + "_" + k].between(0, 1).all()
    assert set(a.test_analysis) == set(d.loc[d.split == "test", "analysis"]) == {TEST}
    assert set(d.split) == set(SPLITS)
    assert (a.program_id == INCUMBENT).sum() == 2
    for field in ["balanced_accuracy", "accuracy", "macro_f1"]:
        assert all(
            a.loc[a.program_id == INCUMBENT, f"{s}_{field}"].nunique() == 1
            for s in SPLITS
        )


def test_all_subjects_against_trial_decisions():
    data = csv(DEST / "subject_metrics.csv")
    main = csv(DEST / "candidate_metrics.csv").set_index("candidate_id")
    cm_cols = [f"cm_{a}{b}" for a in range(4) for b in range(4)]
    for (key, split), group in data.groupby(["candidate_id", "split"], sort=False):
        row = main.loc[key]
        source = row[split + "_prediction_source"]
        assert set(group.prediction_source) == {source}
        path, field = source.split("#")
        preds = csv(ROOT / path)
        ids, index = np.unique(preds.subject, return_inverse=True)
        assert np.array_equal(ids, group.subject_id)
        cells = np.bincount(
            index * 16 + preds.label.to_numpy() * 4 + preds[field].to_numpy(),
            minlength=len(ids) * 16,
        ).reshape(len(ids), 16)
        np.testing.assert_array_equal(cells, group[cm_cols])
        matrices = cells.reshape(-1, 4, 4)
        matrices = np.concatenate([matrices, matrices.sum(0, keepdims=True)])
        diag = matrices.diagonal(axis1=1, axis2=2)
        support, voted = matrices.sum(2), matrices.sum(1)
        n = support.sum(1)
        expected = (support * voted).sum(1) / n**2
        accuracy = diag.sum(1) / n
        f1 = 2 * diag / (support + voted)
        computed = dict(
            trials=n,
            correct=diag.sum(1),
            accuracy=accuracy,
            macro_f1=f1.mean(1),
            balanced_accuracy=(diag / support).mean(1),
            weighted_f1=(support * f1).sum(1) / n,
            cohen_kappa=(accuracy - expected) / (1 - expected),
        )
        for name, v in computed.items():
            np.testing.assert_allclose(
                v, np.r_[group[name], row[split + "_" + name]], rtol=0, atol=1e-13
            )


def test_provenance_and_byte_replay():
    m = read(DEST / "experiment_metadata.json")
    assert m == metadata()
    assert not m["untouched_test"] and not m["test_used_for_selection"]
    assert set(m["csv_sha256"]) == set(FILE_NAMES)
    for p, digest in m["source_sha256"].items():
        assert sha(ROOT / p) == digest
    assert m["protocol"]["test_predictions_added"] == 49
    for column in csv(DEST / "candidate_metrics.csv").filter(regex="_source$").columns:
        for entry in csv(DEST / "candidate_metrics.csv")[column]:
            path, key = entry.split("#")
            assert (ROOT / path).is_file() and key
