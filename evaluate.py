"""Confirm previously frozen programs and reference predictions. No search on test."""

import csv, time, inspect
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    cohen_kappa_score,
)
import grammar as g
import search as s
import classics as c
import compact
from data import load, read, put, sha, SPLIT, ROOT, OUT
from profile_models import measure, export


def emit(rows, method, protocol, ids, y, z, p=None):
    assert len(ids) == len(y) == len(z) and np.isfinite(z).all()
    if p is None:
        p = (z > 0).astype(int)
    for tid, t, v, q in zip(ids, y, z, p):
        rows.append(
            dict(
                method=method,
                protocol=protocol,
                trial_id=tid,
                subject=tid[:3],
                label=int(t),
                score=float(v),
                prediction=int(q),
            )
        )


def references(i, ids, y, rows):
    audit = {}
    for key in read(SPLIT)["references"]:
        d = OUT / "mi" / key / f"fold-{i}"
        with open(d / "predictions.csv", encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        assert [r["trial_id"] for r in data] == ids and [
            r["subject"] for r in data
        ] == [k[:3] for k in ids]
        assert [int(r["label"]) for r in data] == y.tolist()
        p = np.array([[float(r["p0"]), float(r["p1"])] for r in data])
        pred = p.argmax(1)
        assert (
            np.isfinite(p).all()
            and (p >= 0).all()
            and np.allclose(p.sum(1), 1, rtol=0, atol=1e-6)
        )
        assert pred.tolist() == [int(r["prediction"]) for r in data]
        actual = dict(
            accuracy=accuracy_score(y, pred),
            balanced_accuracy=balanced_accuracy_score(y, pred),
            macro_auc_ovr=roc_auc_score(y, p[:, 1]),
            macro_f1=f1_score(y, pred, average="macro"),
            kappa=cohen_kappa_score(y, pred),
        )
        saved = read(d / "result.json")
        assert all(abs(saved[k] - v) < 1e-12 for k, v in actual.items())
        sel = read(d / "selection.json")
        assert (
            max(sel["search"], key=lambda r: r["validation_balanced_accuracy"])["value"]
            == sel["selected"]
        )
        audit[key] = dict(
            metrics=actual,
            sha256=sha(d / "predictions.csv"),
            selected=sel["selected"],
            archive_bytes=next(
                p for p in [d / "checkpoint.pt", d / "model.joblib"] if p.exists()
            )
            .stat()
            .st_size,
        )
        emit(rows, key, "across", ids, y, p[:, 1], pred)
    return audit


def classic_pack(method, hp, state):
    # Encode inference code, array boundaries and dtype layout, no pickle/runtime assets.
    code = "import numpy as np\nBANDS=" + repr(c.BANDS) + "\n"
    code += "\n".join(
        inspect.getsource(f) for f in (c.covariance, c.logm, c.project, c.predict)
    )
    entries = []
    start = 0
    binary = b""
    for x in state:
        raw = x.tobytes()
        binary += raw
        entries.append(
            f'np.frombuffer(w,dtype="{x.dtype.str}",count={x.size},offset={start}).reshape({x.shape})'
        )
        start += len(raw)
    code += (
        f"\ndef score(x,w):return predict(covariance(x)[None],{method!r},{hp},("
        + ",".join(entries)
        + "))[0]\n"
    )
    return code, np.frombuffer(binary, dtype="u1")


def covar(sub):
    file = Path(".local") / ("cov-" + sub + ".npy")
    if not file.exists():
        x, _, _ = load(sub)
        np.save(file, np.stack([c.covariance(t) for t in x]))
    return np.load(file, allow_pickle=False)


def controls(i, f, d, train_y, val_y):
    a = np.concatenate([covar(sub) for sub in f["train"]])
    b = np.concatenate([covar(sub) for sub in f["validation"]])
    x = load(f["validation"][0])[0]
    choices = {}
    costs = []
    for method in c.METHODS:
        start = time.perf_counter()
        hp, history = c.select(a, train_y, b, val_y, method)
        state = c.train(a, train_y, method, hp)
        elapsed = time.perf_counter() - start
        choices[method] = hp, state
        code, w = classic_pack(method, hp, state)
        export(i, method, code, w)
        fn = g.compile_source(code)["score"]
        assert np.allclose([fn(t, w) for t in x], c.predict(b[:60], method, hp, state))
        costs.append(
            dict(
                method=method,
                hp=hp,
                options=history,
                fit_select_seconds=elapsed,
                source=len(code.encode()),
                parameters=w.nbytes,
                other=0,
                bytes=len(code.encode()) + w.nbytes,
                **measure(lambda t: fn(t, w), x, 45),
            )
        )
    put(d / "controls.json", costs)
    return choices


def program(i, method):
    directory = Path(f"models/fold{i}/{method}")
    code = (directory / "predict.py").read_text()
    w = np.fromfile(directory / "weights.bin", dtype="<f4")
    if method in s.CAPS:
        assert len(code.encode()) + w.nbytes <= s.CAPS[method]
    return g.compile_source(code)["score"], w


def personal(sub, x, y, idx, rows, r, choices, cv):
    # All hyperparameters were chosen using other people only.
    X = s.design(g.extract(x, r["atoms"]), r["atoms"])
    pos = np.arange(60)
    for name, train, test in [
        ("within", pos % 20 < 12, pos % 20 >= 12),
        ("run", pos < 40, pos >= 40),
    ]:
        ids = np.array(idx)[test].tolist()
        w = g.fit(X[train], y[train], r["solver"])
        emit(rows, "HL", name, ids, y[test], X[test] @ w[:-1] + w[-1])
        for method, (hp, _) in choices.items():
            state = c.train(cv[train], y[train], method, hp)
            emit(
                rows, method, name, ids, y[test], c.predict(cv[test], method, hp, state)
            )


def masked(people, names, lo, hi):
    X = []
    func = g.compile_source(g.source(names))["features"]
    for sub in people:
        x, _, _ = load(sub)
        x[:, :, :lo] = 0
        x[:, :, hi:] = 0
        X.extend(func(t) for t in x)
    return np.stack(X)


def ablate(f, r, ids, y, rows, tag):
    names = r["atoms"]
    X, t, _ = s.features(f["train"], tuple(names))
    V, _, _ = s.features(f["test"], tuple(names))

    def refit(label, x, v, solver):
        w = g.fit(x, t, solver)
        emit(rows, label, tag, ids, y, v @ w[:-1] + w[-1])

    for j in range(len(names)):
        subset = names[:j] + names[j + 1 :]
        if subset:
            refit(
                "drop_" + str(j), s.design(X, subset), s.design(V, subset), r["solver"]
            )
    refit("lda", s.design(X, names), s.design(V, names), "lda")
    refit("first", X[names[0]], V[names[0]], r["solver"])
    for label, lo, hi in [
        ("active", 400, 2400),
        ("sustained", 800, 2400),
        ("pre", 0, 400),
    ]:
        refit(
            label,
            masked(f["train"], names, lo, hi),
            masked(f["test"], names, lo, hi),
            r["solver"],
        )


def evaluate(i):
    start = time.perf_counter()
    spec = read(SPLIT)
    d = Path(f"results/fold{i}")
    f = spec["folds"][i]
    _, train_y, _ = s.features(f["train"])
    _, val_y, _ = s.features(f["validation"])
    choices = controls(i, f, d, train_y, val_y)
    winner = read(d / "evolution/winners.json")["HL"]
    r, _, _ = s.recover(d / "evolution", winner)
    methods = [*s.CAPS, "Random"] + (["Manual", "R1"] if i == 0 else [])
    funcs = {m: program(i, m) for m in methods}
    ids, labels, rows = [], [], []
    for sub in f["test"]:
        x, y, idx = load(sub)
        ids.extend(idx)
        labels.extend(y)
        cv = covar(sub)
        for method, (fn, w) in funcs.items():
            emit(rows, method, "across", idx, y, np.array([fn(t, w) for t in x]))
        for method, (hp, state) in choices.items():
            emit(rows, method, "across", idx, y, c.predict(cv, method, hp, state))
        personal(sub, x, y, idx, rows, r, choices, cv)
    labels = np.array(labels)
    audit = references(i, ids, labels, rows)
    put(d / "references.json", audit)
    ablate(f, r, ids, labels, rows, "ablation")
    if i == 0:
        compact.register()
        manual = s.recover(Path("results/manual/r2"), 17)[0]
        ablate(f, manual, ids, labels, rows, "manual_ablation")
    s.table(d / "predictions.csv", rows)
    put(d / "evaluation.json", dict(wall=time.perf_counter() - start, rows=len(rows)))
    print(
        f"fold {i}: {len(ids)} independent test trials, reference audit passed",
        flush=True,
    )


if __name__ == "__main__":
    cfg = read(OUT / "config.json")
    assert all(sha(ROOT / k) == v for k, v in cfg["source_sha256"].items())
    assert sha(OUT / "mi/splits.json") == read(SPLIT)["provenance"]["splits.json"]
    put("study/reference_sources.json", cfg["source_sha256"])
    for i in range(5):
        evaluate(i)
