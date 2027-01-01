import numpy as np
BANDS=[(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 36), (36, 40), (8, 30)]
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

def predict(c, method, hp, state):
    if method == "LogMDM":
        d, m = state
        return ((logm(c[:, -1], hp) - m) * d).sum((1, 2))
    W, ix, w = state
    X = project(c[:, [-1]] if method == "CSP-LDA" else c[:, :9], W)
    return X.reshape(len(c), -1)[:, ix] @ w[:-1] + w[-1]

def score(x,w):return predict(covariance(x)[None],'CSP-LDA',5,(np.frombuffer(w,dtype="<f8",count=300,offset=0).reshape((1, 10, 30)),np.frombuffer(w,dtype="<i8",count=10,offset=2400).reshape((10,)),np.frombuffer(w,dtype="<f4",count=11,offset=2480).reshape((11,))))[0]
