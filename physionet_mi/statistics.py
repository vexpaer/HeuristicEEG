"""Regenerate statistics only from released trial predictions. No EEG access."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
)
from .preprocess import NAMES, OUT
from .experiment import verify_lock


def metrics(t):
    y, p = t.label, t.prediction
    m = confusion_matrix(y, p, labels=range(4))
    assert (m.sum(axis=1) > 0).all()
    return dict(
        trials=len(t),
        correct=int((y == p).sum()),
        balanced_accuracy=balanced_accuracy_score(y, p),
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(y, p, average="macro"),
        weighted_f1=f1_score(y, p, average="weighted"),
        cohen_kappa=cohen_kappa_score(y, p),
        **{f"recall_{k}": m[k, k] / m[k].sum() for k in range(4)},
    )


def interval(cm):
    draws = np.random.default_rng(42).integers(0, len(cm), size=(20000, len(cm)))
    totals = cm[draws].sum(axis=1)
    values = (np.diagonal(totals, axis1=1, axis2=2) / totals.sum(axis=2)).mean(1)
    return np.quantile(values, [0.025, 0.975])


def write(frame, name):
    frame.to_csv(OUT / name, index=False, lineterminator="\n")


def report():
    verify_lock()
    d = pd.read_csv(OUT / "predictions.csv")
    assert len(d) == 1803 and set(d.subject) == set(range(90, 110))
    assert not d.duplicated(["subject", "run", "event"]).any()
    assert np.array_equal(
        np.argmax(d[[f"score_{i}" for i in range(4)]].to_numpy(), axis=1), d.prediction
    )
    rows = []
    matrices = []
    for sid, t in d.groupby("subject"):
        rows.append(dict(subject=sid, **metrics(t)))
        matrices.append(confusion_matrix(t.label, t.prediction, labels=range(4)))
    sub = pd.DataFrame(rows)
    write(sub, "subjects.csv")
    lo, hi = interval(np.stack(matrices))
    allrow = dict(
        model="EEG-HL",
        source="measured",
        subjects=len(sub),
        **metrics(d),
        ba_ci95_low=lo,
        ba_ci95_high=hi,
        mean_subject_ba=sub.balanced_accuracy.mean(),
        subject_ba_sd=sub.balanced_accuracy.std(ddof=1),
    )
    write(pd.DataFrame([allrow]), "overall.csv")
    cm = pd.DataFrame(np.sum(matrices, axis=0), index=NAMES, columns=NAMES).rename_axis(
        "true_class"
    )
    cm.to_csv(OUT / "confusion.csv", lineterminator="\n")
    ref = pd.DataFrame(
        [
            [
                "EEG-HL",
                "Constructed rules",
                "measured",
                "fixed 70/19/20",
                allrow["balanced_accuracy"],
                None,
                lo,
                hi,
                "current experiment",
            ],
            [
                "REVE-Base",
                "Fine-tuned",
                "literature",
                "fixed 70/19/20",
                0.6480,
                0.0140,
                None,
                None,
                "REVE Table 3, NeurIPS 2025",
            ],
            [
                "REVE-Base",
                "Frozen",
                "literature",
                "fixed 70/19/20",
                0.5371,
                0.0052,
                None,
                None,
                "REVE Table 3, NeurIPS 2025",
            ],
            [
                "MIND-EEG-Large",
                "Full fine-tuning",
                "literature",
                "random subject-disjoint",
                0.6140,
                None,
                None,
                None,
                "Chen et al. Table 3, arXiv:2612.24072",
            ],
            [
                "MIND-EEG-Large",
                "Linear probe",
                "literature",
                "random subject-disjoint",
                0.4658,
                None,
                None,
                None,
                "Chen et al. Table 3, arXiv:2612.24072",
            ],
        ],
        columns=[
            "model",
            "training",
            "origin",
            "split",
            "balanced_accuracy",
            "reported_sd",
            "ba_ci95_low",
            "ba_ci95_high",
            "source",
        ],
    )
    write(ref, "comparison.csv")
    print(pd.Series(allrow).to_string())
    print(cm.to_string())


if __name__ == "__main__":
    report()
