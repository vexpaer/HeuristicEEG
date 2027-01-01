"""R4. Compare cue responses to an epoch's own later background."""

import numpy as np

from ..signals import BACK, MIRROR, laplacian, norm
from ..revision import ODD, FORE


def whiten(signal, start):
    # Estimate the nuisance covariance separately inside each epoch. Shrink small modes.
    noise = signal[:, :, start:]
    noise = noise - noise.mean(-1, keepdims=True)
    cov = (noise @ noise.transpose(0, 2, 1)) / noise.shape[-1]
    scale = np.median(np.diagonal(cov, axis1=1, axis2=2), axis=1) + 1e-8
    ev, basis = np.linalg.eigh(cov / scale[:, None, None])
    shrink = 1 / np.sqrt(ev.clip(0) + 0.1)
    return (basis * shrink[:, None, :]) @ basis.transpose(0, 2, 1)


def background(x):
    out = {}

    def emit(k, a):
        out["bg_" + k] = a.reshape(len(x), -1).astype("f")

    x = x.astype(float)
    t = x.reshape(len(x), 64, 200, 4).mean(-1)
    w = whiten(t, 50)
    v = t[:, :, :25]
    v = v - v.mean(-1, keepdims=True)
    # Short-latency evoked response, with spatial noise rejection.
    d = np.diff(t, axis=2)
    fine = whiten(d, 50) @ d[:, :, :20]
    h = v[:, :, :15] - v[:, :, :15].mean(-1, keepdims=True)
    emit("raw", norm(h))
    emit("short", norm(w @ h))
    emit("velocity", norm(fine))
    emit("posterior", norm((w @ v)[:, BACK]))
    emit("local", norm((laplacian() @ h)[:, BACK]))
    emit("flash", norm(w @ v))
    s = t[:, :, :50].reshape(len(x), 64, 10, 5).mean(-1)
    q = w @ (s - s.mean(-1, keepdims=True))
    emit("slow", norm(q))
    emit("diff", norm(np.diff(q, axis=2)))
    emit("fold", abs(norm(q[:, ODD] - q[:, MIRROR[ODD]])))
    emit("edge", norm(q[:, FORE + BACK]))
    # Separate odd and even responses before noise rejection to preserve midline structure.
    for name, a in [
        ("odd", t[:, ODD] - t[:, MIRROR[ODD]]),
        ("even", 0.5 * (t + t[:, MIRROR])),
    ]:
        b = whiten(a, 50) @ a[:, :, :40]
        b -= b[:, :, :6].mean(-1, keepdims=True)
        emit(name, norm(b.reshape(len(x), b.shape[1], 10, 4).mean(-1)))
        emit(name + "_rms", np.log1p(np.sqrt(np.mean(b[:, :, 10:] ** 2, axis=2))))
    return out
