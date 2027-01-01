"""R6. Central-only relative suppression across bands, directions and time."""

import numpy as np

from ..signals import MOTOR, matrixlog

BANDS = ((5, 8), (8, 11), (11, 14), (14, 18), (18, 23), (23, 29), (29, 37))


def spatial():
    # 3 x 7 grid. No positional prior from channels outside this strip.
    r, c = np.indices((3, 7)).reshape(2, -1)
    dist = (r[:, None] - r) ** 2 + (c[:, None] - c) ** 2
    nb = (dist == 1).astype(float)
    return np.eye(21) - nb / nb.sum(1, keepdims=True)


def motor(x):
    out = {}

    def emit(k, a):
        out["mu_" + k] = a.reshape(len(x), -1).astype("f")

    # Local spatial contrasts remove the common reference.
    u = x[:, MOTOR].astype(float)
    u -= u.mean(1, keepdims=True)
    d = spatial() @ u
    win = np.hanning(200)
    for k, z in [("strip", u), ("grid", d)]:
        # 1 s windows at 0.5 s intervals, log band energy.
        h = np.lib.stride_tricks.sliding_window_view(z, 200, axis=-1)[:, :, ::100]
        power = abs(np.fft.rfft(h * win, axis=-1)) ** 2
        p = np.stack(
            [np.log(power[..., a:b].mean(3) + 1e-8) for a, b in BANDS], axis=-1
        )
        rel = p - p.mean(1, keepdims=True)
        onset = rel[:, :, :1]
        delayed = rel[:, :, 1:].reshape(len(x), 21, 3, 2, -1).mean(3)
        emit(k + "_erd", delayed - onset)
        emit(k + "_minimum", np.sort(rel[:, :, 1:], axis=2)[:, :, :3].mean(2))
        emit(k + "_sequence", np.concatenate([onset, delayed], axis=2))
        # Remove trial-wide spectral slope and electrode broadband gain.
        a = rel - rel.mean(3, keepdims=True)
        emit(k + "_shape", np.stack([a[:, :, 0], a[:, :, 1:].mean(2)], axis=2))
        emit(k + "_cross", np.tanh(a[:, :, 1:4].mean(2)) * np.tanh(a[:, :, 4:].mean(2)))
        q = a.reshape(len(x), 3, 7, 7, len(BANDS)).mean(1)
        lat = q[:, :3] - q[:, -3:][:, ::-1]
        medial = q[:, 3:4] - (q[:, :3] + q[:, -3:][:, ::-1]) * 0.5
        emit(k + "_sides", np.concatenate([lat, medial], axis=1))
        emit(k + "_strength", np.concatenate([abs(lat), abs(medial)], axis=1).mean(2))

    # Contrast each spectral covariance with a reference from this epoch.
    f = np.fft.rfft(u[:, :, 100:] * np.hanning(700))
    bands = [(5, 8), (8, 14), (14, 19), (19, 29), (29, 38)]
    cov = []
    a, b = np.triu_indices(21)
    for low, high in bands:
        z = f[:, :, round(3.5 * low) : round(3.5 * high)]
        cov.append(matrixlog((z @ z.conj().transpose(0, 2, 1)).real))
    bg = (cov[0] + cov[-1]) / 2
    emit("relative_cov", np.hstack([(h - bg)[:, a, b] for h in cov[1:-1]]))
    emit("band_cov", (cov[1] - cov[3])[:, a, b])
    return out
