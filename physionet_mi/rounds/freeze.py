"""Seal all candidate graphs and weights before running the validation comparison."""

import csv
import json
import numpy as np
from ..experiment import verify_lock, sha, restore, LOCK, evidence
from ..evidence import apply
from ..preprocess import save
from .programs import score, needs, INCUMBENT
from .bank import RESULTS, ROOT, BANK, load_bank

MENU = RESULTS / "menu.json"
PARAMS = RESULTS / "coefficients.bin"
SEAL = RESULTS / "seal.json"
SELECTION = RESULTS / "selection.json"
SOURCES = [
    "__init__",
    "programs",
    "background",
    "jumps",
    "motor",
    "pulses",
    "bank",
    "diagnose",
    "study",
    "inner",
    "freeze",
    "validate",
]
PREFIX = dict(background="bg_", jumps="jump_", motor="mu_", pulses="pulse_")


def hashes(paths):
    return {p.relative_to(ROOT.parent.parent).as_posix(): sha(p) for p in paths}


def fingerprint():
    paths = [ROOT / (s + ".py") for s in SOURCES]
    diagnostics = [
        RESULTS / (k + ".json") for k in (*BANK, "timecourse", "fitted", "nested")
    ]
    return hashes(
        [
            LOCK,
            *paths,
            *diagnostics,
            ROOT / "protocol.md",
            MENU,
            PARAMS,
            RESULTS / "fitted.csv",
            RESULTS / "nested.csv",
        ]
    )


def seal():
    from .study import construct

    verify_lock()
    programs = construct()
    programs[INCUMBENT] = restore()[0]
    params = load_bank(BANK, "fit")
    names = sorted({k for g in programs.values() for k in needs(g)})
    shapes = {k: list(params[k].shape) for k in names}
    buf = b"".join(params[k].astype("<f8").tobytes() for k in names)
    menu = dict(programs=programs, shapes=shapes)
    # Replays must not silently replace an existing pre-validation decision.
    if SEAL.exists():
        if PARAMS.read_bytes() != buf or json.loads(MENU.read_text()) != json.loads(
            json.dumps(menu)
        ):
            raise RuntimeError("Reconstructed menu or weights differ from the seal")
        verify()
        return
    PARAMS.write_bytes(buf)
    save(MENU, menu)
    save(SEAL, dict(candidates=list(programs), sha256=fingerprint()))


def verify():
    verify_lock()
    if json.loads(SEAL.read_text())["sha256"] != fingerprint():
        raise RuntimeError("Modified development program, training output or weights")


def load():
    verify()
    menu = json.loads(MENU.read_text())
    buf = PARAMS.read_bytes()
    offset, params = 0, {}
    for k, shape in menu["shapes"].items():
        w = np.frombuffer(buf, dtype="<f8", count=np.prod(shape), offset=offset)
        params[k] = w.reshape(shape)
        offset += w.nbytes
    assert offset == len(buf)
    return menu["programs"], params


def project(x, weights):
    if x.ndim != 3 or x.shape[1:] != (64, 800) or not np.isfinite(x).all():
        raise ValueError("Expected finite epochs in microvolts: (n, 64, 800)")
    base = {
        k: v for k, v in weights.items() if not k.startswith(tuple(PREFIX.values()))
    }
    z = evidence(x, base) if base else {}
    for name, fn in BANK.items():
        if any(k.startswith(PREFIX[name]) for k in weights):
            for k, v in fn(x).items():
                if k in weights:
                    z[k] = apply(v, weights[k])
    assert set(z) == set(weights) and all(np.isfinite(v).all() for v in z.values())
    return z


def decoder():
    """Load the selected development model for single-epoch or batched inference."""
    programs, states = load()
    record = json.loads(SELECTION.read_text())
    if record["sha256"] != selection_hashes():
        raise RuntimeError("Selection records do not match the pre-validation seal")
    with (RESULTS / "ranking.csv").open(newline="") as f:
        if next(csv.DictReader(f))["program"] != record["winner"]:
            raise RuntimeError("Unexpected selected program")
    graph = programs[record["winner"]]
    params = {k: states[k] for k in needs(graph)}

    def infer(x):
        return score(project(x, params), graph)

    return infer


def selection_hashes():
    return hashes([SEAL, RESULTS / "ranking.csv", RESULTS / "validation.csv"])


if __name__ == "__main__":
    seal()
    menu, params = load()
    print("Sealed", len(menu), "programs and", len(params), "views.")
