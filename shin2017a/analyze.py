"""Paired, fold-weighted analysis of locked per-trial outputs."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
)
from data import SPLIT, read
from classics import METHODS
from search import CAPS

R = Path("results")
SEED = 2721
NBOOT = 20000
NPERM = 100000
KEYS = ["accuracy", "ba", "auc", "f1"]


def agg(d):
    y = d.label.to_numpy()
    p = d.prediction.to_numpy()
    return dict(
        n=len(d),
        accuracy=accuracy_score(y, p),
        ba=balanced_accuracy_score(y, p),
        auc=roc_auc_score(y, d.score) if len(set(y)) > 1 else np.nan,
        f1=f1_score(y, p, labels=[0, 1], average="macro", zero_division=0),
    )


def stats(d, keys):
    return pd.DataFrame(
        [
            dict(zip(keys, ix if isinstance(ix, tuple) else [ix]), **agg(a))
            for ix, a in d.groupby(keys)
        ]
    )


def ci(v):
    rng = np.random.default_rng(SEED)
    b = np.zeros(NBOOT)
    for _, g in v.groupby(level=0):
        b += (
            rng.choice(g.to_numpy(), size=(NBOOT, len(g))).mean(1)
            / v.index.get_level_values(0).nunique()
        )
    return np.quantile(b, [0.025, 0.975])


def paired(sub, target="HL"):
    a = sub[sub.protocol == "across"].pivot(
        index=["fold", "subject"], columns="method", values="accuracy"
    )
    out = []
    for m in list(read(SPLIT)["references"]) + METHODS + ["Random"]:
        diff = (a[target] - a[m]).dropna()
        assert len(diff) == 29
        lo, hi = ci(diff)
        weights = np.array(
            [1 / (5 * len(read(SPLIT)["folds"][i]["test"])) for i, _ in diff.index]
        )
        w = diff.to_numpy() * weights
        test = abs(w.sum())
        rng = np.random.default_rng(SEED)
        null = rng.choice([-1.0, 1.0], (NPERM, len(w))) @ w
        p = (1 + np.sum(abs(null) >= test - 1e-12)) / (1 + NPERM)
        out.append(
            dict(
                other=m,
                delta=w.sum(),
                low=lo,
                high=hi,
                p=p,
                wins=sum(diff > 0),
                ties=sum(diff == 0),
                losses=sum(diff < 0),
            )
        )
    df = pd.DataFrame(out).sort_values("p")
    df["holm"] = np.maximum.accumulate(
        np.minimum(1.0, df.p.to_numpy() * np.arange(len(df), 0, -1))
    )
    return df


def profiles():
    rows = []
    for i in range(5):
        d = R / f"fold{i}"
        p = pd.read_csv(d / "profile.csv")
        for arm in ("evolution", "random"):
            winners = read(d / arm / "winners.json")
            for name, j in winners.items():
                if arm == "random" and name != "HL":
                    continue
                a = p[(p.arm == arm) & (p.id == j)].iloc[0]
                v = read(d / arm / "programs.json")[j]
                rows.append(
                    dict(
                        fold=i,
                        method=name if arm == "evolution" else "Random",
                        solver=v["solver"],
                        atoms="+".join(v["atoms"]),
                        **a.to_dict(),
                    )
                )
        for c in read(d / "controls.json"):
            rows.append(
                dict(
                    fold=i,
                    method=c["method"],
                    solver=str(c["hp"]),
                    arm="classical",
                    ba=max(r["ba"] for r in c["options"]),
                    **{
                        k: c[k]
                        for k in [
                            "source",
                            "parameters",
                            "other",
                            "bytes",
                            "ms",
                            "p95_ms",
                            "peak_bytes",
                            "repeats",
                        ]
                    },
                )
            )
        if i == 0:
            for m in ("R1", "Manual"):
                a = p[p.arm == m].iloc[0]
                rows.append(dict(fold=i, method=m, **a.to_dict()))
    df = pd.DataFrame(rows).rename(columns={"ba": "validation_ba"})
    df.to_csv(R / "deployments.csv", index=False)
    return df


def main():
    df = pd.concat(
        [
            pd.read_csv(R / f"fold{i}" / "predictions.csv").assign(fold=i)
            for i in range(5)
        ],
        ignore_index=True,
    )
    assert (
        df.score.notna().all()
        and not df.duplicated(["method", "protocol", "trial_id"]).any()
    )
    assert df.groupby("trial_id").label.nunique().max() == 1
    spec = read(SPLIT)
    across = df[df.protocol == "across"]
    for m in [*spec["references"], *METHODS, *CAPS, "Random"]:
        a = across[across.method == m]
        assert (
            a.trial_id.nunique() == 1740
            and (a.groupby("subject").label.sum() == 30).all()
        )
    matched = df[
        df.method.isin(["HL"] + METHODS)
        & df.protocol.isin(["across", "within", "run"])
        & df.trial_id.str.contains("r05:t(?:1[3-9]|20)$", regex=True)
    ].copy()
    matched["protocol"] = "matched_" + matched.protocol
    assert len(matched) == 29 * 8 * 4 * 3
    fold0 = across[across.fold == 0].copy()
    fold0["protocol"] = "supplement"
    df = df[~df.method.isin(["Manual", "R1"])]
    external = pd.read_csv(R / "external.csv").assign(
        fold=0, method="Transfer", protocol="external"
    )
    df = pd.concat([df, matched, fold0, external], ignore_index=True)
    keys = ["protocol", "method", "fold"]
    byfold = stats(df, keys)
    bysubject = stats(df, keys + ["subject"])
    byfold.to_csv(R / "fold_metrics.csv", index=False)
    bysubject.to_csv(R / "subjects.csv", index=False)
    post = pd.concat(
        [paired(bysubject, k).assign(target=k) for k in CAPS], ignore_index=True
    ).sort_values("p")
    post["holm"] = np.maximum.accumulate(
        np.minimum(1.0, post.p.to_numpy() * np.arange(len(post), 0, -1))
    )
    post.to_csv(R / "exploratory_caps.csv", index=False)
    paired(bysubject).to_csv(R / "paired.csv", index=False)
    rows = []
    for (protocol, method), a in byfold.groupby(["protocol", "method"]):
        people = bysubject[
            (bysubject.protocol == protocol) & (bysubject.method == method)
        ].set_index(["fold", "subject"])
        lo, hi = ci(people.accuracy)
        assert (
            abs(a.accuracy.mean() - people.accuracy.groupby(level=0).mean().mean())
            < 1e-12
        )
        rows.append(
            dict(
                protocol=protocol,
                method=method,
                subjects=len(people),
                n=a.n.sum(),
                **a[KEYS].mean().to_dict(),
                fold_sd=a.accuracy.std(ddof=1),
                low=lo,
                high=hi,
            )
        )
    total = pd.DataFrame(rows).sort_values(
        ["protocol", "accuracy"], ascending=[True, False]
    )
    total.to_csv(R / "summary.csv", index=False)
    deployments = profiles()
    cost = []
    for i in range(5):
        d = R / f"fold{i}"
        for arm in ("evolution", "random"):
            cost.append(
                dict(
                    fold=i,
                    arm=arm,
                    **read(d / arm / "cost.json"),
                    **read(d / "extraction.json"),
                )
            )
    pd.DataFrame(cost).to_csv(R / "search_cost.csv", index=False)
    print(total.query("protocol=='across'").round(4).to_string(index=False))
    print(paired(bysubject).round(5).to_string(index=False))
    print(
        total[total.method.isin(["HL", "Manual", "Transfer", "R1"])]
        .round(4)
        .to_string(index=False)
    )
    print(
        deployments.groupby("method")[
            ["source", "parameters", "bytes", "ms", "peak_bytes"]
        ]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    main()
