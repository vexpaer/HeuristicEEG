"""Synthesize contrast programs and arbitrate between separate evidence sources."""

import numpy as np
from scipy.linalg import solve
from scipy.special import logsumexp

from ..compose import axes, library, readout, required, term
from ..evidence import C

INCUMBENT = "integrated_24_contrast"


def compile_axis(z, y, subjects, j, depths):
    """Same dictionary and pursuit as the original, allowing fewer training participants."""
    expr = list(library(z, y, j, "gated"))
    X = np.array([term(z, e) for e in expr]).T
    mu, sd = X.mean(0), X.std(0).clip(1e-7)
    X = (X - mu) / sd
    n = len(y)
    ids = np.unique(subjects)
    assert np.array_equal(subjects, np.repeat(ids, 90))
    target = C[y, j]
    bias = target.mean()
    residual = target - bias
    picked, result = [], {}
    # Sum within people, preserving the original direction reliability penalty.
    group = X.T.reshape(X.shape[1], len(ids), 90)
    for step in range(1, max(depths) + 1):
        gains = np.einsum("ksi,si->ks", group, residual.reshape(-1, 90)) / 90
        utility = abs(gains.mean(1)) * (0.65 + 0.35 * abs(np.sign(gains).mean(1)))
        utility[picked] = -np.inf
        picked.append(int(utility.argmax()))
        a = X[:, picked]
        w = solve(
            a.T @ a + np.eye(step) * 0.04 * n, a.T @ (target - bias), assume_a="pos"
        )
        residual = target - bias - a @ w
        if step in depths:
            raw = w / sd[picked]
            result[step] = dict(
                terms=[expr[k] for k in picked],
                weights=raw.tolist(),
                bias=float(bias - mu[picked] @ raw),
            )
    return result


def grow(z, y, s, depths=(24,)):
    paths = [compile_axis(z, y, s, j, depths) for j in range(3)]
    return {d: dict(decoder="contrast", axes=[p[d] for p in paths]) for d in depths}


def source(k):
    if k.startswith(("jump_", "pulse_")):
        return "edge"
    if k.startswith(("cue_", "bg_")) or k.split("_", 1)[1] in {
        "onset",
        "slow",
        "visual",
        "central",
        "low",
        "post",
    }:
        return "potential"
    return "rhythm"


def stack(z, groups):
    return np.column_stack([axes(z, g) for g in groups])


def activity(a, threshold):
    # First three entries are the transient specialist's axes. Pool its directional energy.
    strength = np.hypot(a[:, 0], a[:, 1])
    loud = 0.5 + 0.5 * np.tanh(2.0 * (strength - threshold))
    return np.column_stack([1 - loud, loud])


def arbitrate(z, y, groups, split):
    """Learn the cross-source agreement expected for each class, with optional soft states."""
    v = stack(z, groups)
    sd = v.std(0).clip(1e-6)
    a = v / sd
    threshold = float(np.median(np.hypot(a[:, 0], a[:, 1])))
    membership = activity(a, threshold) if split else np.ones((len(y), 1))
    catalog = []
    for j in range(membership.shape[1]):
        cells = []
        for c in range(4):
            x, w = a[y == c], membership[y == c, j]
            m = w @ x / w.sum()
            r = x - m
            cov = (r.T * w) @ r / w.sum()
            # Shrink covariance to protect against highly correlated specialists.
            cov = 0.9 * cov + 0.1 * np.eye(len(m))
            cells.append(
                dict(
                    center=m.tolist(),
                    precision=np.linalg.inv(cov).tolist(),
                    bias=float(np.log(w.mean()) - 0.5 * np.linalg.slogdet(cov)[1]),
                )
            )
        catalog.append(cells)
    return dict(decoder="agreement", groups=groups, scale=sd.tolist(), catalog=catalog)


def needs(g):
    if g["decoder"] == "agreement":
        return sorted({k for a in g["groups"] for k in required(a)})
    if g["decoder"] == "blend":
        return sorted(set(needs(g["first"])) | set(needs(g["second"])))
    return required(g)


def score(z, g):
    if g["decoder"] == "blend":
        return (
            score(z, g["first"]) / g["scale"][0] + score(z, g["second"]) / g["scale"][1]
        )
    if g["decoder"] != "agreement":
        return readout(z, g)
    a = stack(z, g["groups"]) / g["scale"]
    states = []
    for cells in g["catalog"]:
        values = []
        for cell in cells:
            diff = a - cell["center"]
            dist = np.sum((diff @ cell["precision"]) * diff, axis=1)
            values.append(cell["bias"] - dist / 2)
        states.append(np.column_stack(values))
    # A single trial is scored against both latent response strengths.
    return logsumexp(np.stack(states), axis=0)


def blend(z, x, y):
    def spread(g):
        a = score(z, g)
        return float(np.std(a - a.mean(1, keepdims=True)).clip(1e-5))

    return dict(decoder="blend", first=x, second=y, scale=[spread(x), spread(y)])


def stabilize(z, y, s):
    """Leave out a quarter of each modality twice, then merge recurring expressions."""
    rng = np.random.default_rng(42)
    panels = []
    for repeat in range(2):
        labels = {}
        for group in ("edge", "potential", "rhythm"):
            keys = sorted(k for k in z if source(k) == group)
            labels.update(dict(zip(keys, rng.permutation(len(keys)) % 4)))
        for q in range(4):
            sub = {k: z[k] for k in sorted(z) if labels[k] != q}
            panels.append(grow(sub, y, s)[24])
    pooled, stable = [], []
    for j in range(3):
        weights = {}
        intercept = 0.0
        for g in panels:
            node = g["axes"][j]
            intercept += node["bias"] / len(panels)
            for e, w in zip(node["terms"], node["weights"]):
                weights.setdefault(e, []).append(w)
        pooled.append(
            dict(
                terms=list(weights),
                bias=intercept,
                weights=[sum(ws) / len(panels) for ws in weights.values()],
            )
        )
        # Require repeat occurrences with a consistent sign before joint refitting.
        keep = [e for e, ws in weights.items() if abs(np.sign(ws).sum()) >= 3]
        t = C[y, j]
        x = np.column_stack([term(z, e) for e in keep])
        scale = x.std(0).clip(1e-7)
        a = (x - x.mean(0)) / scale
        w = (
            solve(
                a.T @ a + np.eye(len(keep)) * 0.04 * len(y),
                a.T @ (t - t.mean()),
                assume_a="pos",
            )
            / scale
        )
        stable.append(
            dict(terms=keep, weights=w.tolist(), bias=float(t.mean() - x.mean(0) @ w))
        )
    return dict(decoder="contrast", axes=pooled), dict(decoder="contrast", axes=stable)


def build(z, y, s):
    """Ablate each stage before re-fitting the next, on identical subject partitions."""
    old = {
        k: v
        for k, v in z.items()
        if not k.startswith(("bg_", "jump_", "mu_", "pulse_"))
    }
    programs = {INCUMBENT: grow(old, y, s)[24]}
    for prefix, name in [
        ("bg_", "r4_background"),
        ("jump_", "r5_jumps"),
        ("mu_", "r6_motor"),
    ]:
        old.update({k: v for k, v in z.items() if k.startswith(prefix)})
        programs[name] = grow(old, y, s)[24]
    programs["central"] = grow(
        {k: v for k, v in z.items() if k.startswith("mu_")}, y, s, (12,)
    )[12]
    paths = grow(z, y, s, (12, 24, 40))
    for d, g in paths.items():
        programs[f"r7_pulses_{d}"] = g
    groups = [
        grow({k: v for k, v in z.items() if source(k) == a}, y, s, (12,))[12]
        for a in ("edge", "potential", "rhythm")
    ]
    programs["edges"], programs["potentials"], programs["rhythms"] = groups
    for flag, name in [(False, "joint"), (True, "mixture")]:
        arbiter = arbitrate(z, y, groups, flag)
        programs[name] = arbiter
        programs["blend_" + name] = blend(z, paths[24], arbiter)
    mean, repeat = stabilize(z, y, s)
    programs["r9_mean"] = mean
    programs["r9_repeat"] = repeat
    programs["r9_fused"] = blend(z, mean, programs["mixture"])
    return programs
