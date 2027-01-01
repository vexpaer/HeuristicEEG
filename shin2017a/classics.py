"""Fixed classical controls. FFT band covariance, trace normalization, shrinkage."""

import numpy as np
from scipy.linalg import eigh
from grammar import fit
from search import metrics

BANDS = [
    (4, 8),
    (8, 12),
    (12, 16),
    (16, 20),
    (20, 24),
    (24, 28),
    (28, 32),
    (32, 36),
    (36, 40),
    (8, 30),
]
METHODS = ["CSP-LDA", "FBCSP", "LogMDM"]


def covariance(x):
    # x: one preprocessed 30-channel epoch. 0 <= t < 10 seconds
    a = np.asarray(x[:, 400:2400], float)
    f = np.fft.rfft(a * np.hanning(a.shape[1]))
    out = []
    for lo, hi in BANDS:
        b = f[:, lo * 10 : hi * 10]
        c = (b @ b.conj().T).real
        out.append(c / np.trace(c))
    return np.stack(out)


def logm(c, shrink):
    d, u = np.linalg.eigh(c)
    return (u * np.log((1 - shrink) * d + shrink / 30)[..., None, :]) @ u.swapaxes(
        -2, -1
    )


def project(c, w):
    return np.log(((w @ c) * w).sum(-1).clip(1e-20))


def train(c, y, method, hp):
    if method == "LogMDM":
        r = logm(c[:, -1], hp)
        u, v = [r[y == i].mean(0) for i in (0, 1)]
        return (v - u, (u + v) * 0.5)
    W = []
    full = method == "CSP-LDA"
    for band in [-1] if full else range(9):
        a, b = [c[y == i, band].mean(0) + 0.01 * np.eye(30) / 30 for i in (0, 1)]
        _, v = eigh(b, a + b)
        n = hp if full else 2
        W.append(np.vstack([v.T[:n], v.T[-n:]]))
    W = np.stack(W)
    X = project(c[:, [-1]] if full else c[:, :9], W).reshape(len(c), -1)
    ix = np.arange(X.shape[1])
    if not full:
        fisher = abs(X[y == 1].mean(0) - X[y == 0].mean(0)) / (X.std(0) + 1e-12)
        ix = np.argsort(-fisher)[:hp]
    w = fit(X[:, ix], y, "lda")
    return W, ix, w


def predict(c, method, hp, state):
    if method == "LogMDM":
        d, m = state
        return ((logm(c[:, -1], hp) - m) * d).sum((1, 2))
    W, ix, w = state
    X = project(c[:, [-1]] if method == "CSP-LDA" else c[:, :9], W)
    return X.reshape(len(c), -1)[:, ix] @ w[:-1] + w[-1]


def select(c, y, v, t, method):
    options = {"LogMDM": [0.01, 0.1, 0.3], "CSP-LDA": [2, 3, 5], "FBCSP": [6, 12, 24]}[
        method
    ]
    runs = []
    for hp in options:
        state = train(c, y, method, hp)
        runs.append(dict(hp=hp, **metrics(t, predict(v, method, hp, state))))
    return max(runs, key=lambda r: r["ba"])["hp"], runs
