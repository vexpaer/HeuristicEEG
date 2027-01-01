"""Fold-local synthesis with matched random control. No test-data argument."""

import json, time, gzip, hashlib, itertools, csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import grammar as g
from data import load, read, put, SPLIT

CAPS = {"HL1": 1000, "HL5": 5000, "HL20": 20000, "HL": float("inf")}
BASE = tuple(g.ATOMS)
SOLVERS = ("lda", "robust", "group", "ridge", "diag", "sparse")


def metrics(y, z):
    p = z > 0
    pos = y == 1
    tp = np.sum(p & pos)
    tn = np.sum(~p & ~pos)
    a = pos.sum()
    b = len(y) - a
    e = len(y) - tp - tn
    assert np.isfinite(z).all() and a * b > 0
    return dict(
        accuracy=float((tp + tn) / len(y)),
        ba=float((tp / a + tn / b) / 2),
        f1=float(tp / (2 * tp + e) + tn / (2 * tn + e)),
        auc=float((rankdata(z)[pos].sum() - a * (a + 1) / 2) / (a * b)),
    )


def table(file, rows):
    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def features(people, names=BASE):
    bag = []
    labels = []
    ids = []
    for s in people:
        file = Path(".local") / (
            hashlib.sha256(g.source(names).encode()).hexdigest()[:12] + s + ".npz"
        )
        if file.exists():
            with np.load(file, allow_pickle=False) as f:
                X = {k: f[k] for k in names}
                y = f["y"]
                ix = f["ix"].tolist()
        else:
            x, y, ix = load(s)
            X = g.extract(x, names)
            np.savez(file, **X, y=y, ix=ix)
        bag.append(X)
        ids.extend(ix)
        labels.extend(y)
    return (
        {k: np.concatenate([b[k] for b in bag]) for k in names},
        np.array(labels),
        ids,
    )


def design(X, names):
    return np.hstack([X[k] for k in names])


def ordering(r):
    return -r["ba"], r["bytes"], r["id"]


def proposals(log, errors, rng, arity, adaptive):
    # G1 mates two atoms; G2 crosses a good G1 program with one new atom.
    seeds = log[:48]
    parents = seeds if arity == 2 else log[48:88]
    pool = []
    seen = set()
    for r in sorted(parents, key=ordering) if adaptive else parents:
        for s in seeds:
            a = tuple(sorted(set(r["atoms"] + s["atoms"])))
            if len(a) != arity or a in seen:
                continue
            seen.add(a)
            cost = 0.0
            if adaptive:
                # Minimize shared failures; reward reliable and compact parents.
                both = np.mean(errors[r["id"]] & errors[s["id"]])
                cost = (
                    both
                    - 0.45 * (r["ba"] + s["ba"])
                    + 0.002 * np.log(r["bytes"] + s["bytes"])
                    + rng.gumbel() * 0.017
                )
            pool.append((cost, a, [r["id"], s["id"]]))
    if adaptive:
        pool.sort()
    else:
        rng.shuffle(pool)
    for j, (_, a, p) in enumerate(pool[:40]):
        yield list(a), SOLVERS[j % len(SOLVERS)], p


def run(train, val, fold, arm, out):
    X, y, _ = train
    V, t, ids = val
    rng = np.random.default_rng(4100 + fold)
    log, errors, weights, scores = [], [], [], []
    start = time.perf_counter()
    cpu = time.process_time()

    def evaluate(a, solver, parents):
        tick = time.perf_counter()
        w = g.fit(design(X, a), y, solver)
        z = design(V, a) @ w[:-1] + w[-1]
        code = g.source(a).encode()
        r = dict(
            id=len(log),
            atoms=a,
            solver=solver,
            parents=parents,
            source=len(code),
            parameters=w.nbytes,
            other=0,
            bytes=len(code) + w.nbytes,
            sha256=hashlib.sha256(code + w.tobytes()).hexdigest(),
            **metrics(t, z),
            seconds=time.perf_counter() - tick,
        )
        log.append(r)
        weights.append(w)
        errors.append((z > 0) != t)
        scores.append(z)

    for a in BASE:
        evaluate([a], "lda", [])
    for arity in (2, 3):
        for args in proposals(log, errors, rng, arity, arm == "evolution"):
            evaluate(*args)
    assert len(log) == len(set(tuple(r["atoms"]) for r in log)) == 128
    assert len({r["sha256"] for r in log}) == 128
    put(
        out / "cost.json",
        dict(
            cpu=time.process_time() - cpu,
            wall=time.perf_counter() - start,
            calls=len(log),
        ),
    )
    put(out / "programs.json", log)
    with gzip.open(out / "validation.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial_id", "label"] + list(range(len(log))))
        writer.writerows(zip(ids, t, *scores))
    # Persist every fitted state in log order. Each byte count is explicit.
    (out / "states.bin").write_bytes(b"".join(w.tobytes() for w in weights))
    winners = {
        k: min((r for r in log if r["bytes"] <= b), key=ordering)["id"]
        for k, b in CAPS.items()
    }
    put(out / "winners.json", winners)
    return log, winners


def develop(i):
    f = read(SPLIT)["folds"][i]
    dest = Path(f"results/fold{i}")
    start = time.perf_counter()
    train = features(f["train"])
    val = features(f["validation"])
    put(dest / "extraction.json", dict(shared_seconds=time.perf_counter() - start))
    for arm in ("evolution", "random"):
        run(train, val, i, arm, dest / arm)
    return train, val


def recover(dest, index):
    log = read(dest / "programs.json")
    r = log[index]
    w = np.frombuffer(
        (dest / "states.bin").read_bytes(),
        dtype="<f4",
        count=r["parameters"] // 4,
        offset=sum(v["parameters"] for v in log[:index]),
    )
    code = g.source(r["atoms"])
    assert hashlib.sha256(code.encode() + w.tobytes()).hexdigest() == r["sha256"]
    return r, code, w
