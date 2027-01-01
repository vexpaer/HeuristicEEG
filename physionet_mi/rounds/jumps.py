"""R5. Search for coherent, short voltage steps relative to within-epoch noise."""

import numpy as np

from ..signals import ix, MIRROR, BACK, norm
from ..revision import FORE


def traces(x):
    def mean(names):
        return x[:, ix(names)].mean(1)

    def odd(names):
        left = ix(names)
        return (x[:, left] - x[:, MIRROR[left]]).mean(1)

    # Different ocular field gradients. These are EEG projections, not EOG measurements.
    brow = mean("FP1 FP2 FPZ")
    temples = mean("T9 T10 T7 T8")
    sides = odd("F7 FT7 AF7")
    return np.stack(
        [
            sides,
            odd("FC5 FT7 T7"),
            sides - odd("F3 FC3 AF3"),
            odd("AF7 F7") - odd("T9 T7"),
            brow - temples,
            brow - mean("AF3 AFZ AF4"),
            brow - mean("FZ F3 F4 CZ"),
            brow - mean("AF7 AF8 F7 F8"),
            mean("AF3 AFZ AF4") - temples,
            mean("FP1 FP2") - mean("P7 P8"),
        ],
        axis=1,
    )


def robust(d):
    late = d[:, :, 100:]
    base = np.median(late, axis=2, keepdims=True)
    spread = np.median(abs(late - base), axis=2, keepdims=True)
    return np.arcsinh((d[:, :, :100] - base) / (1.48 * spread + 0.05))


def jumps(x):
    scores, strengths, patches, gradients = [], [], [], []
    x = x.astype(float)
    s = traces(x)
    # For each center in 0.12–3.59 s, compare equal intervals on both sides.
    times = np.arange(24, 720)
    running = np.pad(s.cumsum(-1), ((0, 0), (0, 0), (1, 0)))
    for width in (3, 7, 14, 24):
        raw = (
            running[:, :, times + width]
            + running[:, :, times - width]
            - 2 * running[:, :, times]
        ) / width
        d = robust(raw)
        gradients.append(d.reshape(len(x), 10, 10, 10).mean(-1))
        # A shift should agree in sign across nearby sensors.
        h = np.median(d[:, :4], axis=1)
        v = np.median(d[:, 4:], axis=1)
        pair = np.stack([h, v], axis=1)
        at = abs(pair).argmax(-1)
        peak = np.take_along_axis(pair, at[:, :, None], axis=2).squeeze(-1)
        scores.append(
            np.concatenate(
                [peak, abs(peak), pair.mean(2), abs(pair).mean(2), pair.std(2)], axis=1
            )
        )
        extrema = np.stack(
            [
                d.max(2),
                d.min(2),
                abs(d).max(2),
                np.mean(abs(d), axis=2),
                np.mean(d, axis=2),
            ],
            axis=-1,
        )
        strengths.append(extrema)
        # Extract all electrodes around the strongest event in each projection.
        if width in (7, 24):
            for j in range(2):
                i = at[:, j] + 24
                a = np.take_along_axis(x, i[:, None, None] + np.arange(-24, 36), axis=2)
                step = a[:, :, 24:].mean(2) - a[:, :, :24].mean(2)
                step = norm(step[:, :, None]).squeeze(-1)
                patches.append(np.concatenate([step, abs(step)], axis=1))
    out = {}

    def emit(name, value):
        out["jump_" + name] = value.reshape(len(x), -1).astype("f")

    surf = np.stack(scores, axis=1)
    emit("compass", surf)
    emit("agreement", np.concatenate([np.sign(surf), np.tanh(surf), abs(surf)], 2))
    emit("range", np.stack(strengths, 1))
    g = np.stack(gradients, 1)
    emit("direction", g)
    emit("intensity", abs(g))
    emit("aligned", np.stack(patches, 1))
    # Scale signed and rectified responses separately before pooling across time.
    b = s.reshape(len(x), 10, 80, 10).mean(3)
    offset = b[:, :, :3].mean(2, keepdims=True)
    late = b[:, :, 20:]
    z = np.arcsinh((b[:, :, 3:19] - offset) / (late.std(2, keepdims=True) + 0.05))
    emit("displacement", z)
    emit("distance", abs(z))
    emit(
        "drift",
        np.arcsinh(
            (b[:, :, 3:19] - offset)
            / (np.diff(late, axis=-1).std(2, keepdims=True) + 0.05)
        ),
    )
    a = z[:, :4].mean(1)
    b = z[:, 4:].mean(1)
    emit(
        "axis", np.stack([a * b, a**2 - b**2, abs(a) - abs(b), np.hypot(a, b)], axis=1)
    )
    # Short bursts in temporal / periocular regions, relative to each channel's later power.
    d = x[:, FORE + BACK]
    f = np.fft.rfft(d, axis=2)
    bursts = []
    for lo, hi in [(1, 8), (8, 20), (20, 40), (40, 57)]:
        z = np.zeros_like(f)
        z[:, :, 4 * lo : 4 * hi] = f[:, :, 4 * lo : 4 * hi]
        p = np.fft.irfft(z, axis=2).reshape(len(x), d.shape[1], 40, 20)
        p = np.log(np.mean(p**2, axis=3) + 1e-7)
        bursts.append(p[:, :, 1:7] - np.median(p[:, :, 10:], axis=2, keepdims=True))
    emit("bursts", np.stack(bursts, 1))
    emit("spike", np.stack(bursts[2:], 1).max(-1))
    return out
