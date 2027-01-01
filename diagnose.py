"""Only inspect fold 0 development trials. Signed differences are RMI minus LMI."""

import numpy as np
import pandas as pd
from data import SPLIT, read, load


def run():
    f = read(SPLIT)["folds"][0]
    z = pd.read_csv("results/fold0/evolution/validation.csv.gz")
    winner = read("results/fold0/evolution/winners.json")["HL"]
    stats = []
    for s in f["train"] + f["validation"]:
        x, y, ids = load(s)
        m = (
            x[:, [12, 13, 14, 15, 25, 24, 27, 26]]
            .astype(float)
            .reshape(60, 2, 4, 14, 200)
        )
        pow = np.log(1e-30 + abs(np.fft.rfft(m * np.hanning(200))) ** 2)
        lateral = pow[:, 0] - pow[:, 1]
        sign = 2 * y - 1
        cond = {"all": np.ones(60, bool)}
        if s in f["validation"]:
            d = z[z.trial_id.str[:3] == s]
            assert list(d.trial_id) == ids
            cond["miss"] = (d[str(winner)].values > 0) != y
        for label, ix in cond.items():
            effect = (lateral[ix] * sign[ix, None, None, None]).mean(0)
            stats.append(
                dict(
                    subject=s,
                    subset=label,
                    n=int(ix.sum()),
                    **{
                        f"hz{j}": v
                        for j, v in enumerate(effect[:, 2:12, 1:41].mean((0, 1)), 1)
                    },
                    **{
                        f"t{j - 2}": v
                        for j, v in enumerate(effect[:, :, 8:14].mean((0, 2)))
                    },
                    **{
                        f"pair{j}": v
                        for j, v in enumerate(effect[:, 2:12, 8:14].mean((1, 2)))
                    },
                )
            )
    d = pd.DataFrame(stats)
    d.to_csv("results/development_effect.csv", index=False)
    base = d.iloc[:20, 3:].mean()
    print(base.iloc[:40].sort_values().head(10), base.iloc[40:])
    print(
        d.iloc[20:][
            [
                "subject",
                "subset",
                "n",
                "hz10",
                "hz11",
                "hz12",
                "hz20",
                "pair0",
                "pair1",
                "pair2",
                "pair3",
            ]
        ].round(3)
    )
    print("Validation errors by run")
    print(pd.crosstab(z.trial_id.str[:7], (z[str(winner)] > 0) != z.label))


if __name__ == "__main__":
    run()
