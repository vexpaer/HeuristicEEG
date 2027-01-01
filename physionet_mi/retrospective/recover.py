"""Recover the early menu's missing nested and validation predictions without test data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from ..compose import axes, leaf_scores, library, readout, required, term
from ..evidence import C, ba, fit, train_data
from ..experiment import evidence, restore
from ..preprocess import LOCAL, OUT, PARTS, batches
from ..rounds.bank import OLD, RESULTS
from ..rounds.freeze import load, decoder
from ..rounds.inner import outer_data
from ..rounds.programs import INCUMBENT

HERE = Path(__file__).resolve().parent
EXTRA = HERE / "early_weights.bin"
KEYS = ["subject", "run", "event", "offset_200hz", "label"]
COLUMNS = ["subject", "label"]


def persist(path, data):
    """A replay must agree with any previously released file."""
    if path.exists():
        previous = path.read_bytes()
        if path.suffix != ".bin":
            previous = previous.replace(b"\r\n", b"\n")
        if previous != data:
            raise RuntimeError(f"Reproduction mismatch: {path.name}")
    else:
        path.write_bytes(data)


def store_csv(name, t):
    persist(HERE / name, t.to_csv(index=False, lineterminator="\n").encode())


def menus():
    decoder()  # verifies both historical locks and the recorded validation selection
    late, weights = load()
    early = json.loads((OUT / "menu.json").read_bytes())
    assert len(early) == 33 and len(late) == 18
    assert early.keys() & late.keys() == {INCUMBENT}
    incumbent, reference = restore()
    assert early[INCUMBENT] == late[INCUMBENT] == incumbent
    for k, w in reference.items():
        np.testing.assert_array_equal(weights[k], w)
    return early, late, weights


def fold_axis(z, y, people, j, mode, depths):
    # compose.grow uses a literal 70-person reshape. Preserve its operations
    # and column order with the actual count of outer-training people instead.
    ids = np.unique(people)
    assert len(ids) in {56, 70} and np.array_equal(people, np.repeat(ids, 90))
    expr = list(library(z, y, j, mode))
    x = np.column_stack([term(z, e) for e in expr])
    mu, sd = x.mean(0), x.std(0).clip(1e-7)
    x = (x - mu) / sd
    t = C[y, j]
    t0 = t.mean()
    residual = t - t0
    picked, paths = [], {}
    for step in range(1, max(depths) + 1):
        gains = (x * residual[:, None]).reshape(len(ids), 90, -1).mean(1)
        reliability = abs(np.sign(gains).mean(0))
        utility = abs(gains.mean(0)) * (0.65 + 0.35 * reliability)
        utility[picked] = -np.inf
        picked.append(int(utility.argmax()))
        a = x[:, picked]
        coef = solve(
            a.T @ a + 0.04 * len(y) * np.eye(step), a.T @ (t - t0), assume_a="pos"
        )
        residual = t - t0 - a @ coef
        if step in depths:
            w = coef / sd[picked]
            paths[step] = dict(
                terms=[expr[k] for k in picked],
                weights=w.tolist(),
                bias=float(t0 - mu[picked] @ w),
            )
    return paths


def reconstruct(z, y, people, keys):
    # The dictionaries, checkpoints and three parallel readouts are those of compose.construct.
    motor = {
        k
        for k in z
        if k.startswith(("strip_", "surface_", "motor_"))
        or k.split("_", 1)[1]
        in {"balance", "motor", "median", "votes", "mu", "beta", "broad", "joint"}
    }
    branches = [
        ("original", keys[0], "linear", (3, 8, 16)),
        ("revised", keys[0] | keys[1], "gated", (3, 8, 16)),
        ("integrated", set(z), "gated", (5, 12, 24)),
        ("motor", motor, "gated", (5, 12)),
    ]
    graphs = {}
    for branch, names, mode, depths in branches:
        sub = {k: z[k] for k in sorted(names)}
        paths = [fold_axis(sub, y, people, j, mode, depths) for j in range(3)]
        for d in depths:
            for method in ("contrast", "route", "density"):
                g = dict(axes=[p[d] for p in paths], decoder=method)
                if method == "density":
                    a = axes(z, g)
                    g.update(
                        centers=[a[y == i].mean(0).tolist() for i in range(4)],
                        scales=[a[y == i].std(0).clip(0.04).tolist() for i in range(4)],
                    )
                graphs[f"{branch}_{d:02}_{method}"] = g
    return graphs


def nested(early):
    y, s = train_data()
    keys = [set(leaf_scores([k], "oof")) for k in OLD]
    full = reconstruct(leaf_scores(OLD, "oof"), y, s, keys)
    assert json.loads(json.dumps(full)) == early, "Full 33-graph replay failed"
    print("33 full graphs reproduced exactly", flush=True)
    archive = pd.read_csv(RESULTS / "nested.csv")
    np.testing.assert_array_equal(archive[COLUMNS], np.column_stack([s, y]))
    predictions = {k: np.full(len(y), -1, int) for k in early}
    seen = np.zeros(len(y), int)
    for yt, st, inside, hold, out in outer_data([]):
        assert not set(st) & set(s[hold]) and hold.sum() == 1260
        graphs = reconstruct(inside, yt, st, keys)
        for name, graph in graphs.items():
            predictions[name][hold] = readout(out, graph).argmax(1)
        seen[hold] += 1
        print("Nested fold", int(s[hold][0]), "complete", flush=True)
    assert np.all(seen == 1)
    np.testing.assert_array_equal(predictions.pop(INCUMBENT), archive[INCUMBENT])
    store_csv("nested.csv", pd.DataFrame(dict(subject=s, label=y, **predictions)))


def supplement(early, weights):
    # The second release includes 48 of the 54 first-menu views. Verify the rest
    # independently against the original training-only fits before freezing them.
    train = leaf_scores(OLD, "fit")
    used = {k for g in early.values() for k in required(g)}
    for k in used & weights.keys():
        np.testing.assert_array_equal(weights[k], train[k])
    missing = sorted(used - weights.keys())
    assert len(missing) == 6
    y, _ = train_data()
    for k in missing:
        folder = LOCAL / ("rhythm" if k.startswith("strip_") else "train_views")
        blocks = []
        for i in PARTS["train"]:
            with np.load(folder / f"{i}.npz") as f:
                blocks.append(f[k])
        np.testing.assert_array_equal(fit(np.vstack(blocks), y), train[k])
    persist(EXTRA, b"".join(train[k].astype("<f8").tobytes() for k in missing))
    print("Recovered and verified", missing, flush=True)
    return {k: train[k] for k in used}, {k: list(train[k].shape) for k in missing}


def validation(early, params):
    archive = pd.read_csv(RESULTS / "validation.csv")
    rows = []
    for x, events in batches("validation"):
        z = evidence(x, params)
        scores = {name: readout(z, g) for name, g in early.items()}
        assert all(np.isfinite(a).all() for a in scores.values())
        for i, event in enumerate(events):
            rows.append(
                dict(**event, **{k: int(v[i].argmax()) for k, v in scores.items()})
            )
    out = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(out[KEYS + [INCUMBENT]], archive[KEYS + [INCUMBENT]])
    ref = pd.read_csv(OUT / "validation.csv").set_index("name")
    for name in early:
        np.testing.assert_allclose(
            ba(out.label, out[name]),
            ref.at[name, "balanced_accuracy"],
            rtol=0,
            atol=1e-14,
        )
    store_csv("validation.csv", out.drop(columns=INCUMBENT))
    print("All 33 validation BA values and shared predictions matched", flush=True)


if __name__ == "__main__":
    first, _, w = menus()
    params, shapes = supplement(first, w)
    persist(HERE / "shapes.json", (json.dumps(shapes, indent=2) + "\n").encode())
    nested(first)
    validation(first, params)
