"""Small array-language compiler. Primitives emit both training and deployment code."""

import numpy as np

# Topologically ordered straight-line code. Dependencies are traced at export.
OPS = {}
ATOMS = {}


def op(name, deps, rhs):
    OPS[name] = (deps, rhs)


def atom(name, deps, rhs):
    ATOMS[name] = (deps, rhs)


op("m", "", "x[[12,13,14,15,25,24,27,26]].reshape(2,4,-1)")
op(
    "a",
    "",
    "x[[0,1,2,3,8,12,13,14,15,16,17,18,19,20,7,5,6,4,9,25,24,27,26,29,28,23,22,21]].reshape(2,14,-1)",
)
op("l", "m", "m-m.mean(1,keepdims=True)")
op("b", "m", "m[:,[0,1,0,2]]-m[:,[2,3,1,3]]")
op("g", "m", "m.mean(1,keepdims=True)")
op("r", "ma", "m-a[:,[2,11,9,10]].mean(1,keepdims=True)")
op("p", "m", "m-m[:,:,::-1].mean(2,keepdims=True)")
# All Fourier windows are local, integer-Hz, with no inter-trial operations.
for spatial in "mlbgar":
    key = "f" + spatial
    op(
        key,
        spatial,
        f"n.fft.rfft({spatial}.reshape(2,-1,14,200)*n.hanning(200))[...,1:41]",
    )
    d = "d" + spatial
    op(d, [key], f"abs({key})**2+1e-30")
    v = "v" + spatial
    op(
        v,
        [d],
        f"n.stack([n.log({d}[...,i-1:j].mean(-1)) for i,j in [(7,10),(11,14),(15,21),(22,30)]],-1)",
    )
    h = "h" + spatial
    op(h, [v], f"{v}[0]-{v}[1]")
    for mode, rhs in {
        "level": f"{h}[:,2:12].mean(1)",
        "erd": f"{h}[:,2:12].mean(1)-{h}[:,:2].mean(1)",
        "burst": f"n.quantile({h}[:,2:12],[.2,.5,.8],axis=1)",
        "dynamics": f"{h}[:,2:12].reshape({h}.shape[0],5,2,4).mean(2)",
        "rebound": f"{h}[:,12:].mean(1)-{h}[:,4:12].mean(1)",
        "slope": f"n.diff({h}[:,2:12].mean(1),axis=-1)",
    }.items():
        atom(spatial + "_" + mode, [h], rhs)

for spatial in "mlba":
    f = "f" + spatial
    # Normalized imaginary cross spectrum and real coherence across homologues.
    c = "c" + spatial
    op(c, [f], f"{f}[0]*{f}[1].conj()/(1e-30+abs({f}[0])*abs({f}[1]))")
    atom(spatial + "_phase", [c], f"{c}[:,2:12,6:30].imag.mean(1)")
    atom(
        spatial + "_spectrum",
        ["d" + spatial],
        f"n.diff(n.log(d{spatial}[:,:,2:12,4:35].mean(2)),axis=0)",
    )

for tag, sl in [
    ("pre", "0:400"),
    ("start", "400:800"),
    ("late", "800:2400"),
    ("stop", "2400:2800"),
]:
    # Dynamic potential differences, normalized within each trial.
    key = "e" + tag
    op(key, "a", f"n.diff(a[:,:,{sl}],axis=0)[0].reshape(14,-1,10).mean(-1)")
    atom(
        "erp_" + tag, [key], f"({key}-{key}.mean(1,keepdims=True))/({key}.std()+1e-15)"
    )


def source(names):
    """Emit a fully self-contained NumPy predictor with a flat float32 state."""
    lines = ["import numpy as n", "def features(x):", " x=x.astype(float)"]
    seen = set()

    def add(k):
        if k not in seen:
            deps, code = OPS[k]
            for dep in deps:
                add(dep)
            lines.append(f" {k}={code}")
            seen.add(k)

    returns = []
    for name in names:
        deps, rhs = ATOMS[name]
        for dep in deps:
            add(dep)
        returns.append("(" + rhs + ").ravel()")
    lines += [
        " return n.concatenate([" + ",".join(returns) + "])",
        "def score(x,w):return features(x)@w[:-1]+w[-1]",
    ]
    return "\n".join(lines) + "\n"


def compile_source(code):
    env = {}
    exec(code, env)
    return env


def extract(x, names):
    lengths = [len(compile_source(source([k]))["features"](x[0])) for k in names]
    func = compile_source(source(names))["features"]
    mat = np.stack([func(t) for t in x])
    assert np.isfinite(mat).all() and mat.shape[1] == sum(lengths)
    return dict(zip(names, np.split(mat, np.cumsum(lengths)[:-1], axis=1)))


def fit(X, y, solver):
    """Train-only location, scale and closed-form linear discriminants."""
    X = np.asarray(X, dtype=float)
    s = X.std(0).clip(1e-18)
    z = X / s
    if solver == "robust":
        mid = np.median(z, axis=0)
        z = np.clip(z, mid - 2.5, mid + 2.5)
    u, v = (z[y == i].mean(0) for i in range(2))
    d = v - u
    r = z - np.where(y[:, None] == 1, v, u)
    if solver == "group":
        # Each contiguous group is a training subject (60 trials).
        if len(r) % 60 == 0:
            a = r.reshape(-1, 60, len(d))
            r = (a - a.mean(1, keepdims=True)).reshape(r.shape)
        else:
            r = r - r.mean(0)
    if solver == "diag":
        w = d / (0.3 + r.var(0))
    elif solver == "sparse":
        w = d * (np.abs(d) >= np.quantile(np.abs(d), 0.8))
    else:
        ridge = {"lda": 0.35, "robust": 0.75, "group": 0.12, "ridge": 3.0}[
            solver
        ] * len(z)
        if z.shape[1] > len(z):
            w = (
                d - r.T @ np.linalg.solve(r @ r.T + ridge * np.eye(len(z)), r @ d)
            ) / ridge
        else:
            w = np.linalg.solve(r.T @ r + ridge * np.eye(len(d)), d)
    w /= np.linalg.norm(w) + 1e-30
    return np.r_[w / s, -w @ ((u + v) * 0.5)].astype("<f4")
