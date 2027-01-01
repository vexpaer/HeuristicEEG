"""Round 3. Distill the winning recovery program into sign + offset contrasts."""

import manual, refine
import grammar as g


def register():
    refine.register()
    for k in "mlrb":
        h = "h" + k
        for tag, code in [
            ("post", f"n.tanh({h}[:,2:12].mean(1)-{h}[:,12:].mean(1))"),
            ("fade", f"n.tanh({h}[:,2:7].mean(1)-{h}[:,7:12].mean(1))"),
            ("early", f"n.tanh({h}[:,2:6]).mean(1)"),
            ("sustain", f"n.tanh({h}[:,4:12]).mean(1)"),
        ]:
            g.atom(k + "_" + tag, [h], code)


def round3():
    top = ["m_burst", "l_burst", "r_burst", "b_vote", "b_recovery"]
    for tag in ("post", "fade", "early", "sustain"):
        for base in ("ml", "mr", "lb", "mlrb"):
            yield [k + "_signed" for k in base] + ["b_" + tag], "group"
        yield top + ["b_" + tag], "group"
        yield top + [k + "_" + tag for k in "mlr"], "group"
    for k in "mlrb":
        yield [k + "_signed", k + "_post"], "group"
        yield top + [k + "_signed"], "group"


if __name__ == "__main__":
    register()
    manual.run("r3", list(round3()))
