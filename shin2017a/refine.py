"""Second round. Bound outliers before pooling, add persistence and spatial consensus."""

import grammar as g
import manual


def register():
    manual.register()
    for k in "mlrb":
        h = "h" + k
        q = "q" + k
        j = "j" + k
        for kind, deps, rhs in [
            ("switch", [h], f"n.diff(n.tanh({h}[:,2:12]),axis=1).std(1)"),
            ("signed", [h], f"n.sign({h}[:,2:12]).mean(1)"),
            ("streak", [h], f"n.tanh(({h}[:,2:11]+{h}[:,3:12])*.5).mean(1)"),
            ("agreement", [q], f"n.tanh({q}[:,2:12].mean(0)).mean(0)"),
            ("tail", [h], f"n.tanh({h}[:,6:12]).mean(1)"),
            ("recovery", [j], f"n.tanh({j}[:,2:12].mean(1)-{j}[:,12:].mean(1))"),
            (
                "within",
                [h],
                f"n.tanh({h}[:,2:12]-n.median({h}[:,2:12],axis=2,keepdims=True)).mean(1)",
            ),
            (
                "covote",
                [h, q],
                f"(n.tanh({h}[:,2:12,1::2])*n.abs(n.tanh({q}[:,2:12]))).mean(1)",
            ),
        ]:
            g.atom(k + "_" + kind, deps, rhs)


def round2():
    prior = ["m_burst", "l_burst", "r_burst", "b_vote"]
    for k in (
        "switch",
        "signed",
        "streak",
        "agreement",
        "tail",
        "recovery",
        "within",
        "covote",
    ):
        group = [s + "_" + k for s in "mlrb"]
        yield group, "group"
        yield prior + group, "group"
        yield prior + ["b_" + k], "group"
    # Trial-level morphology and burst shape may have complementary failures.
    for k in (
        "m_dynamics",
        "l_dynamics",
        "r_dynamics",
        "b_dynamics",
        "b_phase",
        "m_slope",
        "r_slope",
        "a_slope",
    ):
        yield prior + [k], "group"


if __name__ == "__main__":
    register()
    manual.run("r2", list(round2()))
