"""Second-generation signal operators prompted by training-only cue and error diagnostics."""

import numpy as np
from .signals import ix, MIRROR, norm, MOTOR, BACK, laplacian, spectral
from .preprocess import batches, LOCAL
from .evidence import construct

L = ix("FP1 AF7 F7 FT7 FC5 T7 T9")
R = MIRROR[L]
FORE = ix("FP1 FPZ FP2 AF7 AF3 AFZ AF4 AF8 F7 F3 FZ F4 F8 FT7 FT8 T9 T10")
ODD = np.flatnonzero(MIRROR > np.arange(64))
FRONT = ix(
    "F7 FT7 FC5 F8 FT8 FC6 FP1 FPZ FP2 AF7 AF3 AFZ AF4 AF8 T7 T8 T9 T10 PO3 POZ PO4 O1 OZ O2 IZ"
)


def temporal(x, lo, hi, b):
    return x[:, :, lo:hi].reshape(len(x), 64, -1, b).mean(-1)


def revised(x, requested=None):
    out = {}

    def add(k, a):
        if requested is None or k in requested:
            out[k] = a.reshape(len(x), -1).astype("f")

    x = x.astype(float)
    t = temporal(x, 0, 800, 10)
    baseline = t[:, :, :3].mean(2, keepdims=True)
    s = t[:, :, 4:20] - baseline
    # Signed early step and even (polarity-free) companion.
    odd = s[:, ODD] - s[:, MIRROR[ODD]]
    even = s[:, ODD] + s[:, MIRROR[ODD]]
    add("cue_step", norm(s))
    add("cue_abs", np.abs(norm(s)))
    add("cue_fold", np.concatenate([np.abs(norm(odd)), np.abs(norm(even))], axis=1))
    add("cue_odd", norm(odd))
    add("cue_even", norm(even))
    add("cue_speed", norm(np.diff(t[:, :, :16], axis=2)))
    add("cue_front", norm(s[:, FRONT]))
    add("cue_posterior", norm(s[:, BACK]))
    add("cue_long", norm(t[:, :, 4:40:3] - baseline))
    # First 200 ms can have sharper posterior components than the ocular step.
    e = temporal(x, 0, 80, 4)
    e -= e.mean(2, keepdims=True)
    add("cue_vflash", norm(e[:, BACK]))
    add("cue_flash", norm(e))
    add("cue_curve", norm(laplacian() @ e))
    # Divide each electrode by its ongoing variability, with a spatial floor.
    noise = t[:, :, 20:].std(2, keepdims=True)
    scale = noise + 0.35 * np.median(noise, axis=1, keepdims=True) + 1e-6
    add("cue_adapt", np.tanh(s / scale))
    add("cue_reverse", norm(t[:, :, :16] - t[:, :, 20:].mean(2, keepdims=True)))
    # Spatial outer products preserve orientation while discarding sign.
    q = norm(s[:, FRONT])
    u, v = np.triu_indices(len(FRONT))
    add("cue_product", (q @ q.transpose(0, 2, 1))[:, u, v])
    d = np.concatenate([odd, even], axis=1)
    add("cue_amplitude", np.log(np.mean(np.square(d), axis=-1) + 1e-6))
    # Relative horizontal and vertical shifts, plus event-to-background surprise.
    hor = (t[:, L] - t[:, R]).mean(1)
    ver = t[:, ix("FP1 FPZ FP2 AF3 AFZ AF4")].mean(1) - t[:, BACK].mean(1)
    z = np.stack([hor, ver, t[:, FORE].mean(1), t[:, MOTOR].mean(1)], axis=1)
    z = (z - z[:, :, :3].mean(2, keepdims=True)) / (
        z[:, :, 20:].std(2, keepdims=True) + 1e-6
    )
    a = np.arcsinh(z[:, :, 3:21])
    add("cue_polarity", np.concatenate([a, abs(a), abs(np.diff(a, axis=-1))], axis=-1))
    add(
        "cue_dominance",
        np.stack([abs(a[:, 0]) - abs(a[:, 1]), abs(a[:, 0]), abs(a[:, 1])], axis=1),
    )
    # Recenter rhythmic changes on the central strip.
    m = spectral(laplacian() @ x)[:, MOTOR, :, 1:5]
    m -= m.mean(1, keepdims=True)
    add("motor_time", m.reshape(len(x), 21, 2, 2, 4).mean(3))
    add("motor_rank", np.argsort(np.argsort(m, axis=1), axis=1).mean(2))
    assert all(np.isfinite(v).all() for v in out.values())
    return out


if __name__ == "__main__":
    dest = LOCAL / "revision"
    dest.mkdir(exist_ok=True)
    for x, rows in batches("train"):
        np.savez(dest / f"{rows[0]['subject']}.npz", **revised(x))
    construct("revision", "revision")
