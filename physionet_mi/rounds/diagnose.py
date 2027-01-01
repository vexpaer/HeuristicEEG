"""Construction-only time course and counterfactual direction checks."""

import numpy as np
from ..preprocess import batches, CHANNELS, save
from ..evidence import C, train_data
from ..signals import ix, MIRROR
from .bank import RESULTS, baseline


def timecourse():
    y, _ = train_data()
    wrong = baseline(y).argmax(1) != y
    profiles = []
    for x, rows in batches("train"):
        z = x.reshape(len(x), 64, 80, 10).mean(-1)
        z -= z[:, :, :3].mean(-1, keepdims=True)
        profiles.append(z)
    t = np.concatenate(profiles)
    summary = {}
    for j in range(2):
        a = C[y, j]
        keep = a != 0
        target = np.sign(a[keep])[:, None, None]
        v = t[keep] * target
        d = np.mean(v, axis=0) / (np.std(v, axis=0) + 1e-6)
        peak = abs(d).max(axis=0)
        summary[str(j)] = []
        for i in range(1, 20):
            top = np.argsort(-abs(d[:, i]))[:4]
            row = [i * 50, float(peak[i]), [CHANNELS[k] for k in top]]
            print(j, row[0], round(row[1], 3), row[2])
            summary[str(j)].append(row)
    left = ix("F7 FT7 T7")
    h = (t[:, left] - t[:, MIRROR[left]]).mean(1)
    v = t[:, ix("FP1 FP2 FPZ")].mean(1) - t[:, ix("O1 O2 OZ")].mean(1)
    for k, signal in [("horizontal", h), ("vertical", v)]:
        step = signal[:, 7:12].mean(1)
        noise = signal[:, 20:].std(1).clip(1e-6)
        summary[k] = {}
        for i in range(4):
            ratio = step / noise
            q = np.percentile(ratio[y == i], [25, 50, 75])
            miss = np.percentile(ratio[(y == i) & wrong], [25, 50, 75])
            summary[k][str(i)] = dict(all=q.tolist(), missed=miss.tolist())
            print(k, i, q.round(2), miss.round(2))
    save(RESULTS / "timecourse.json", summary)


if __name__ == "__main__":
    timecourse()
