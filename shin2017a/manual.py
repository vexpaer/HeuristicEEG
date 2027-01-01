"""Feedback-directed supplementary experiments. Never reads any fold except 0 development."""

from pathlib import Path
import time, hashlib, gzip, csv
import numpy as np
import grammar as g
from data import SPLIT, read, put
from search import features, design, metrics, ordering


def register():
    # A difference of lateralities: the same spectral structure in occipital
    # cortex is a nuisance proxy, not necessarily motor activity.
    g.op("o", "a", "a[:,[10,11,12,13]]")
    g.op("fo", "o", "n.fft.rfft(o.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]")
    new = []
    for k in "mlrbo":
        f = "f" + k
        v = "u" + k
        g.op(
            v,
            [f],
            f"n.stack([n.log(1e-30+(abs({f}[...,i-1:j])**2).mean(-1)) for i,j in [(6,9),(10,14),(15,18),(20,26),(28,35)]],-1)",
        )
        h = "j" + k
        g.op(h, [v], f"{v}[0]-{v}[1]")
        g.op("q" + k, [h], f"{h}[...,1::2]-({h}[...,::2][...,:-1]+{h}[...,2::2])*.5")
        if k == "o":
            continue
        for kind, dep, expr in [
            ("peak", [h], f"{h}[:,2:12,1::2]"),
            ("curve", ["q" + k], f"q{k}[:,2:12]"),
            ("surround", [h, "jo"], f"({h}-jo.mean(0))[:,2:12,1::2]"),
            ("local", ["q" + k, "qo"], f"(q{k}-qo.mean(0))[:,2:12]"),
            ("vote", ["q" + k], f"n.tanh(q{k}[:,2:12])"),
            ("relative", [h], f"({h}-{h}.mean(0))[:,2:12,1::2]"),
        ]:
            name = k + "_" + kind
            g.atom(name, dep, f"n.quantile({expr},[.2,.5,.8],axis=1)")
            new.append(name)
    return new


def round1(names):
    for k in names:
        yield [k], "lda"
    for kind in ("peak", "curve", "surround", "local", "vote", "relative"):
        yield [k + "_" + kind for k in "mlr"], "group"
        yield ["m_burst", "l_burst", "r_burst", "b_" + kind], "group"
    yield ["m_burst", "l_burst", "r_burst", "erp_pre"], "group"
    yield ["m_burst", "l_burst", "r_burst", "erp_start"], "group"
    yield ["m_burst", "l_burst", "r_burst", "erp_stop"], "group"


def run(stage, programs):
    tic = time.perf_counter()
    out = Path("results/manual") / stage
    out.mkdir(exist_ok=True, parents=True)
    f = read(SPLIT)["folds"][0]
    names = tuple(sorted({k for a, _ in programs for k in a}))
    X, y, _ = features(f["train"], names)
    V, t, ids = features(f["validation"], names)
    start = time.perf_counter()
    log, weights, scores = [], [], []
    for a, solver in programs:
        w = g.fit(design(X, a), y, solver)
        z = design(V, a) @ w[:-1] + w[-1]
        code = g.source(a).encode()
        r = dict(
            id=len(log),
            atoms=a,
            solver=solver,
            source=len(code),
            parameters=w.nbytes,
            other=0,
            bytes=len(code) + w.nbytes,
            sha256=hashlib.sha256(code + w.tobytes()).hexdigest(),
            **metrics(t, z),
            by_subject=metrics_by_subject(t, z),
        )
        log.append(r)
        weights.append(w)
        scores.append(z)
    put(out / "programs.json", log)
    put(
        out / "cost.json",
        dict(extraction=start - tic, wall=time.perf_counter() - start, calls=len(log)),
    )
    (out / "states.bin").write_bytes(b"".join(w.tobytes() for w in weights))
    with gzip.open(out / "validation.csv.gz", "wt", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial_id", "label"] + list(range(len(log))))
        writer.writerows(zip(ids, t, *scores))
    for r in sorted(log, key=ordering)[:12]:
        print(
            r["id"],
            r["atoms"],
            r["solver"],
            round(r["ba"], 3),
            round(r["auc"], 3),
            r["by_subject"],
        )


def metrics_by_subject(y, z):
    return [
        int(np.sum((s > 0) == a)) for a, s in zip(y.reshape(-1, 60), z.reshape(-1, 60))
    ]


if __name__ == "__main__":
    run("r1", list(round1(register())))
