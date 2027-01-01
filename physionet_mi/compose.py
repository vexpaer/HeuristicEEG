"""A small program synthesizer. All structure and coefficients come from S001–070."""

from itertools import combinations
import numpy as np
from scipy.linalg import solve
from .evidence import C, AXES, train_data, ba
from .preprocess import LOCAL, OUT, save


def leaf_scores(generations, kind):
    data = {}
    for name in generations:
        with np.load(LOCAL / f"{name}_{kind}.npz") as f:
            for k in f.files:
                assert k not in data
                data[k] = f[k]
    return data


def term(z, spec):
    op, j, k, *rest = spec
    a = z[k][:, j]
    if op == "response":
        return a
    if op == "saturate":
        return np.tanh(a)
    if op == "amplitude":
        return np.log1p(abs(a))
    if op == "dominance":
        b = z[rest[0]][:, 1]
        return (abs(a) - abs(b)) / (0.5 + abs(a) + abs(b))
    if op == "consensus":
        b = z[rest[0]][:, j]
        return np.tanh(a) * np.tanh(b)
    if op == "confirm":
        b = z[rest[0]][:, j]
        return np.where(a * b > 0, np.sign(a) * np.sqrt(abs(a * b)), 0.0)
    if op == "switch":
        b = z[rest[0]][:, 2]
        return np.tanh(a) * np.tanh(b)
    raise ValueError(op)


def library(z, y, axis, mode):
    # Propose partners on construction data. No target information at inference.
    keys = sorted(z)
    for k in keys:
        yield ("response", axis, k)
        if mode != "linear":
            yield ("saturate", axis, k)
    if mode == "linear":
        return
    ranked = []
    for j in range(3):
        t = C[y, j]
        ranked.append(
            sorted(keys, key=lambda k: -np.corrcoef(t, np.tanh(z[k][:, j]))[0, 1])[:8]
        )
    if axis == 2:
        for j in (0, 1):
            for k in keys:
                yield ("amplitude", j, k)
            for a, b in combinations(ranked[j], 2):
                yield ("consensus", j, a, b)
        for a in ranked[0]:
            for b in ranked[1]:
                yield ("dominance", 0, a, b)
    else:
        for a, b in combinations(ranked[axis], 2):
            yield ("confirm", axis, a, b)
        if mode == "gated":
            for a in ranked[axis]:
                for b in ranked[2]:
                    yield ("switch", axis, a, b)


def grow(z, y, people, axis, mode, depths):
    expr = list(library(z, y, axis, mode))
    X = np.column_stack([term(z, e) for e in expr])
    mu = X.mean(0)
    sd = X.std(0).clip(1e-7)
    X = (X - mu) / sd
    t = C[y, axis]
    t0 = t.mean()
    residual = t - t0
    picked = []
    paths = {}
    trace = []
    # Uniform participant support discourages a term driven by a single participant.
    for step in range(1, max(depths) + 1):
        gains = (X * residual[:, None]).reshape(70, 90, -1).mean(1)
        avg = gains.mean(0)
        reliability = abs(np.sign(gains).mean(0))
        utility = abs(avg) * (0.65 + 0.35 * reliability)
        utility[picked] = -np.inf
        winner = int(utility.argmax())
        picked.append(winner)
        A = X[:, picked]
        coef = solve(
            A.T @ A + 0.04 * len(y) * np.eye(step), A.T @ (t - t0), assume_a="pos"
        )
        residual = t - t0 - A @ coef
        trace.append(
            dict(
                term=expr[winner],
                gain=float(utility[winner]),
                residual=float(np.mean(residual**2)),
            )
        )
        if step in depths:
            w = coef / sd[picked]
            paths[step] = dict(
                terms=[expr[j] for j in picked],
                weights=w.tolist(),
                bias=float(t0 - mu[picked] @ w),
            )
    return paths, trace


def head(z, node):
    return (
        np.column_stack([term(z, e) for e in node["terms"]])
        @ np.asarray(node["weights"])
        + node["bias"]
    )


def axes(z, graph):
    return np.column_stack([head(z, g) for g in graph["axes"]])


def required(graph):
    return sorted({k for g in graph["axes"] for expr in g["terms"] for k in expr[2:]})


def readout(z, graph):
    h = axes(z, graph)
    if graph["decoder"] == "contrast":
        return h @ C.T
    if graph["decoder"] == "route":
        # First choose a task family, then use the sign of its specialist.
        u, b, q = h.T
        family = (q >= 0).astype(float)
        return np.column_stack(
            [
                family + 0.3 * np.tanh(u),
                family - 0.3 * np.tanh(u),
                1 - family + 0.3 * np.tanh(b),
                1 - family - 0.3 * np.tanh(b),
            ]
        )
    if graph["decoder"] == "density":
        centers = np.array(graph["centers"])
        scales = np.array(graph["scales"])
        return -0.5 * np.sum(
            ((h[:, None] - centers) / scales) ** 2 + 2 * np.log(scales), axis=2
        )
    raise ValueError(graph["decoder"])


def describe(z, y, graph):
    h = axes(z, graph)
    scores = readout(z, graph)
    acc = {}
    for j, name in enumerate(AXES):
        t = C[y, j]
        acc[name] = ba(t[t != 0] > 0, h[t != 0, j] > 0)
    return dict(ba=ba(y, scores.argmax(1)), n_views=len(required(graph)), **acc)


def search(z, y, people, branch, mode, depths=(3, 8, 16)):
    assert np.array_equal(people, np.repeat(np.arange(1, 71), 90))
    paths, traces = zip(*(grow(z, y, people, j, mode, depths) for j in range(3)))
    save(OUT / f"{branch}_lineage.json", dict(zip(AXES, traces)))
    menu = {}
    for d in depths:
        for decoder in ["contrast", "route", "density"]:
            graph = dict(axes=[p[d] for p in paths], decoder=decoder)
            if decoder == "density":
                a = axes(z, graph)
                graph.update(
                    centers=[a[y == i].mean(0).tolist() for i in range(4)],
                    scales=[a[y == i].std(0).clip(0.04).tolist() for i in range(4)],
                )
            name = f"{branch}_{d:02}_{decoder}"
            menu[name] = graph
    return menu


def construct():
    y, people = train_data()
    base = leaf_scores(["initial"], "oof")
    z = leaf_scores(["initial", "revision"], "oof")
    menu = search(base, y, people, "original", "linear")
    menu.update(search(z, y, people, "revised", "gated"))
    z.update(leaf_scores(["rhythm"], "oof"))
    menu.update(search(z, y, people, "integrated", "gated", (5, 12, 24)))
    motor = {
        k: v
        for k, v in z.items()
        if k.startswith(("strip_", "surface_", "motor_"))
        or k.split("_", 1)[1]
        in {"balance", "motor", "median", "votes", "mu", "beta", "broad", "joint"}
    }
    menu.update(search(motor, y, people, "motor", "gated", (5, 12)))
    diagnostics = {name: describe(z, y, g) for name, g in menu.items()}
    for name, r in diagnostics.items():
        print(name, *[round(float(v), 4) for v in r.values()])
    save(OUT / "construction.json", diagnostics)
    save(OUT / "menu.json", menu)
    return menu


if __name__ == "__main__":
    construct()
