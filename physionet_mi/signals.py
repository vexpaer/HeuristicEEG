"""Executable single-epoch evidence primitives. No IDs, targets or cross-trial reference."""

from functools import lru_cache
import numpy as np
from .preprocess import CHANNELS


def ix(names):
    return [CHANNELS.index(s) for s in names.split()]


MOTOR = list(range(21))
BACK = ix("P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 POZ PO4 PO8 O1 OZ O2 IZ")
LEFT = ix("FC5 FC3 FC1 C5 C3 C1 CP5 CP3 CP1")
RIGHT = ix("FC6 FC4 FC2 C6 C4 C2 CP6 CP4 CP2")
MIDDLE = ix("FC1 FCZ FC2 C1 CZ C2 CP1 CPZ CP2")
MIRROR = np.array(
    [
        CHANNELS.index("T9")
        if k == "T10"
        else CHANNELS.index(
            k[:-1] + str(int(k[-1]) + (-1 if int(k[-1]) % 2 == 0 else 1))
        )
        if k[-1].isdigit()
        else j
        for j, k in enumerate(CHANNELS)
    ]
)
BANDS = [(4, 7), (8, 10), (11, 14), (15, 20), (21, 29), (30, 40)]


@lru_cache(None)
def laplacian():
    import mne

    pos = {
        k.upper(): v
        for k, v in mne.channels.make_standard_montage("standard_1005")
        .get_positions()["ch_pos"]
        .items()
    }
    loc = np.array([pos[k] for k in CHANNELS])
    dist = np.linalg.norm(loc[:, None] - loc[None], axis=2)
    weights = np.exp(-0.5 * (dist / 0.038) ** 2)
    np.fill_diagonal(weights, 0)
    weights = (weights + weights[MIRROR][:, MIRROR]) / 2
    return np.eye(64) - weights / weights.sum(1, keepdims=True)


def norm(x):
    return x / (np.sqrt((x * x).mean(axis=(1, 2), keepdims=True)) + 1e-9)


def spectral(x):
    f = np.fft.rfft(x.reshape(*x.shape[:2], 4, 200) * np.hanning(200))
    p = np.abs(f) ** 2
    return np.stack([np.log(p[..., i : j + 1].mean(-1) + 1e-10) for i, j in BANDS], -1)


def matrixlog(c):
    # SPD logarithm of unit mean-eigenvalue covariance plus isotropic noise.
    c = c / (np.trace(c, axis1=1, axis2=2)[:, None, None] / c.shape[-1] + 1e-12)
    vals, vecs = np.linalg.eigh(c)
    return (vecs * np.log(vals.clip(min=0) + 0.06)[:, None, :]) @ vecs.transpose(
        0, 2, 1
    )


def logcov(x, picks, bands):
    d = x[:, picks]
    f = np.fft.rfft(d * np.hanning(d.shape[-1]), axis=2)
    a, b = np.triu_indices(len(picks))
    results = []
    for low, high in bands:
        h = f[:, :, low * 4 : high * 4 + 1]
        c = (h @ h.conj().transpose(0, 2, 1)).real
        results.append(matrixlog(c)[:, a, b])
    return np.hstack(results)


def blocks(x, requested=None):
    """Generate only requested branches on final data."""
    assert x.ndim == 3 and x.shape[1:] == (64, 800)
    out = {}

    def want(k):
        return requested is None or k in requested

    def emit(k, a):
        if want(k):
            out[k] = a.reshape(len(x), -1).astype(np.float32)

    x = x.astype(float)
    x -= x.mean(2, keepdims=True)
    for prefix, signal in [("car", x), ("lap", laplacian() @ x)]:
        if requested is not None and not any(
            k.startswith(prefix + "_") for k in requested
        ):
            continue
        q = spectral(signal)
        rel = q - q.mean(axis=1, keepdims=True)
        emit(prefix + "_power", rel.mean(2))
        emit(prefix + "_change", rel[:, :, 1:].mean(2) - rel[:, :, 0])
        emit(prefix + "_motor", rel[:, MOTOR].mean(2))
        emit(prefix + "_median", np.median(rel[:, MOTOR], axis=2))
        emit(prefix + "_slope", np.diff(rel.mean(2), axis=-1))
        # Lateral and midline contrasts within the same trial.
        side = q[:, LEFT] - q[:, RIGHT]
        mid = q[:, MIDDLE] - (q[:, LEFT] + q[:, RIGHT]) / 2
        emit(prefix + "_balance", np.concatenate([side, mid], axis=1).mean(2))
        emit(prefix + "_votes", np.tanh(np.concatenate([side, mid], axis=1)).mean(2))
        for tag, idx, t, b in [
            ("onset", range(64), 120, 10),
            ("slow", range(64), 800, 50),
            ("visual", BACK, 160, 8),
            ("central", MOTOR, 800, 25),
        ]:
            k = prefix + "_" + tag
            if want(k):
                z = signal[:, list(idx), :t].reshape(len(x), len(idx), -1, b).mean(-1)
                emit(k, norm(z - z.mean(-1, keepdims=True)))
        for tag, picks, bands in [
            ("mu", MOTOR, [(7, 14)]),
            ("beta", MOTOR, [(15, 30)]),
            ("broad", MOTOR, [(7, 30)]),
            ("low", MOTOR, [(1, 6)]),
            ("post", BACK, [(1, 7), (8, 20)]),
            ("joint", MOTOR, [(7, 11), (12, 17), (18, 30)]),
        ]:
            k = prefix + "_" + tag
            if want(k):
                emit(k, logcov(signal, picks, bands))
    assert all(np.isfinite(v).all() for v in out.values())
    return out
