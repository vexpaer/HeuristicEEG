"""R7. Distinguish abrupt coherent shifts from reversals and oscillatory noise."""

import numpy as np

from .jumps import traces
from ..signals import ix, MIRROR


def pulses(x):
    x = x.astype(float)
    t = traces(x)
    out = {}

    def emit(k, a):
        out["pulse_" + k] = a.reshape(len(t), -1).astype("f")

    # Each channel pair votes on a step. Adjacent windows should agree on direction.
    c = np.pad(t.cumsum(2), ((0, 0), (0, 0), (1, 0)))
    i = np.arange(20, 770)
    parts, surprise, agreement = [], [], []
    for w in (4, 9, 18):
        a = (c[:, :, i + w] + c[:, :, i - w] - 2 * c[:, :, i]) / w
        noise = a[:, :, 180:]
        # Use a trimmed reference to retain sensitivity if there is another late shift.
        sigma = np.partition(abs(noise), 400, axis=2)[:, :, 400:401]
        z = np.arcsinh(a / (sigma + 0.08))
        early = z[:, :, :100]
        q = np.stack([z[:, :4].mean(1), z[:, 4:].mean(1)], axis=1)
        parts.append(q)
        peak = np.max(abs(early), axis=2)
        ref = np.max(abs(z[:, :, 250:].reshape(len(x), 10, 5, 100)), axis=3)
        surprise.extend(
            [
                peak - np.median(ref, axis=2),
                peak - ref.max(2),
                early.max(2) + early.min(2),
            ]
        )
        # Is one direction dominant over its opposite, or is this a transient oscillation?
        win = early.reshape(len(x), 10, 4, 25)
        p, n = win.max(3), -win.min(3)
        agreement.extend([p - n, abs(p - n), np.maximum(p, n)])
    emit("asymmetry", np.stack(agreement, 1))
    emit("surprise", np.stack(surprise, 1))
    wave = np.mean(parts, axis=0)[:, :, :100]
    peak = abs(wave).argmax(2)
    signed = np.take_along_axis(wave, peak[:, :, None], axis=2)
    broad = np.mean(parts, axis=0)
    arc = []
    for j in (0, 1):
        i = peak[:, j, None, None] + np.arange(-15, 45)
        a = np.take_along_axis(broad, i.clip(0), axis=2)
        shape = a.reshape(len(x), 2, 12, 5).mean(3)
        arc.extend([shape, abs(shape), shape * np.sign(signed[:, j : j + 1])])
    emit("wave", np.stack(arc, 1))
    # Compare activity on two orthogonal axes around the earliest prominent excursion.
    simultaneous = np.hypot(wave[:, 0], wave[:, 1])
    when = simultaneous.argmax(1)
    compass = []
    for q in parts:
        at = np.take_along_axis(q, when[:, None, None], axis=2)
        compass.extend(
            [at, abs(at), at**2, at / (np.linalg.norm(at, axis=1, keepdims=True) + 0.1)]
        )
    emit("angle", np.stack(compass, axis=1))
    # Symmetric and antisymmetric topography of the fastest edge in each time interval.
    picks = ix("FP1 AF7 AF3 F7 F5 F3 F1 FT7 FC5 T7 T9 P7 P5 PO7 PO3 O1")
    u = x[:, picks]
    v = x[:, MIRROR[picks]]
    t = np.concatenate([u - v, u + v], axis=1)
    filt = np.pad(t.cumsum(2), ((0, 0), (0, 0), (1, 0)))
    feats = []
    for w in [6, 15]:
        a = (filt[:, :, 2 * w :] - 2 * filt[:, :, w:-w] + filt[:, :, : -2 * w]) / w
        sd = np.mean(abs(a[:, :, 200:]), axis=2, keepdims=True)
        s = np.arcsinh(a[:, :, 20 - w : 120 - w] / (sd + 0.05))
        z = s.reshape(len(t), len(picks) * 2, 4, 25)
        feats.extend([z.max(3), z.min(3), abs(z).max(3)])
    emit("mirror", np.stack(feats, axis=1))
    return out
