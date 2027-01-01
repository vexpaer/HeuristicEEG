"""Third construction round: compare midline and lateral spectral peaks across time."""

import numpy as np
from .preprocess import LOCAL, batches
from .signals import MOTOR, laplacian, ix
from .evidence import construct


def rhythms(x, requested=None):
    result = {}

    def emit(k, a):
        if requested is None or k in requested:
            result[k] = a.reshape(len(x), -1).astype("f")

    # Central projections use no trial metadata and no other participants at deployment.
    x = x.astype(float)
    x -= x.mean(axis=2, keepdims=True)
    for proj, u in [("strip", x[:, MOTOR]), ("surface", laplacian()[MOTOR] @ x)]:
        # Two seconds per half, half-Hz bins. Compare a peak to a log-linear local background.
        f = np.abs(np.fft.rfft(u.reshape(len(x), 21, 2, 400) * np.hanning(400))) ** 2
        p = np.stack(
            [
                np.log(f[:, :, :, lo * 2 : hi * 2].mean(3) + 1e-9)
                for lo, hi in [
                    (4, 7),
                    (7, 10),
                    (10, 13),
                    (13, 16),
                    (16, 21),
                    (21, 26),
                    (26, 31),
                    (31, 40),
                ]
            ],
            axis=-1,
        )
        rel = p - p.mean(1, keepdims=True)
        curve = -np.diff(rel, n=2, axis=3)
        v = rel.reshape(len(x), 3, 7, 2, 8).mean(1)
        medial = v[:, 2:5].mean(1)
        lateral = (v[:, :2].mean(1) + v[:, 5:].mean(1)) / 2
        side = v[:, :2].mean(1) - v[:, 5:].mean(1)
        contrast = np.stack([medial - lateral, side], axis=1)
        emit(proj + "_shape", curve.mean(2))
        emit(proj + "_contrast", contrast)
        emit(proj + "_profile", rel)
        emit(proj + "_curvature", -np.diff(contrast, n=2, axis=-1))
        emit(proj + "_recurrence", np.tanh(rel[:, :, 0]) * np.tanh(rel[:, :, 1]))
        # Each channel's activity relative to flanks of the mu and beta bands.
        q = np.stack(
            [
                p[..., 1:3].mean(-1) - (p[..., 0] + p[..., 3]) * 0.5,
                p[..., 4:6].mean(-1) - (p[..., 3] + p[..., 6]) * 0.5,
            ],
            axis=-1,
        )
        emit(proj + "_peaks", q - q.mean(1, keepdims=True))
        # Correlation of band-limited signals between neighboring columns.
        a = ix("FC5 FC3 FC1 FCZ FC2 FC4 C5 C3 C1 CZ C2 C4 CP5 CP3 CP1 CPZ CP2 CP4")
        spect = np.fft.rfft(u * np.hanning(800))
        links = []
        for lo, hi in [(6, 9), (9, 13), (13, 19), (19, 25), (25, 32)]:
            t = spect[:, :, 4 * lo : 4 * hi]
            unit = t / np.sqrt(np.sum(abs(t) ** 2, axis=-1, keepdims=True) + 1e-10)
            c = (unit[:, a] * unit[:, np.array(a) + 1].conj()).sum(-1)
            links.extend([c.real, c.imag])
        emit(proj + "_edges", np.stack(links, axis=-1))
    return result


if __name__ == "__main__":
    d = LOCAL / "rhythm"
    d.mkdir(exist_ok=True)
    for x, rows in batches("train"):
        np.savez(d / f"{rows[0]['subject']}.npz", **rhythms(x))
    construct("rhythm", "rhythm")
