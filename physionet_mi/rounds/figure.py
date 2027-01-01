"""Render all validation candidates and all paired subject changes at 180 mm."""

import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bank import RESULTS, ROOT
from .programs import INCUMBENT

NAMES = {
    INCUMBENT: "Original program",
    "r4_background": "R4   Background",
    "r5_jumps": "R5   Step detection",
    "r6_motor": "R6   Central rhythms",
    "r7_pulses_12": "R7   Waveform · 12",
    "r7_pulses_24": "R7   Waveform · 24",
    "r7_pulses_40": "R7   Waveform · 40",
    "joint": "R8   Joint profiles",
    "mixture": "R8   Two states",
    "blend_joint": "R8   Joint + R7",
    "blend_mixture": "R8   Two states + R7",
    "r9_mean": "R9   Mean rule",
    "r9_repeat": "R9   Recurring terms",
    "r9_fused": "R9   Mean + states",
    "edges": "Steps only",
    "potentials": "Potentials only",
    "rhythms": "Rhythm group only",
    "central": "Central strip only",
}
INK, MUTED, RULE = "#152F42", "#465E70", "#DCE3E8"
BEST, LOSS = "#00695C", "#A44120"


def figure():
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    ranking = pd.read_csv(RESULTS / "ranking.csv").set_index("program")
    new = json.loads((RESULTS / "selection.json").read_text())["winner"]
    people = pd.read_csv(RESULTS / "subjects.csv")
    overall = pd.read_csv(RESULTS / "overall.csv").set_index("program")
    assert set(NAMES) == set(ranking.index)
    row = overall.loc[new]
    fig = plt.figure(figsize=(180 / 25.4, 133 / 25.4), facecolor="white")
    a = fig.add_axes([0.205, 0.20, 0.282, 0.596])
    b = fig.add_axes([0.672, 0.20, 0.252, 0.596])
    fig.text(
        0.022,
        0.939,
        "PhysioNet-MI   /   Four-class validation",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.022,
        0.893,
        "EEG-HL     ·     S071–089     ·     1,734 trials     ·     18 programs frozen before validation",
        color=MUTED,
        fontsize=8.4,
    )
    fig.text(0.022, 0.836, "a    Balanced accuracy (%)", fontsize=9.3, weight="bold")
    fig.text(
        0.58, 0.836, "b    Change by participant (pp)", fontsize=9.3, weight="bold"
    )
    for ax in (a, b):
        ax.tick_params(length=0, pad=4, colors=MUTED, labelsize=7.0)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=RULE, linewidth=0.55)
    a.set(
        xlim=(34, 65),
        xticks=[35, 40, 45, 50, 55, 60, 65],
        ylim=(18.15, -0.6),
        yticks=[],
    )
    ref = ranking.loc[INCUMBENT].balanced_accuracy * 100
    a.axvline(ref, color=MUTED, linewidth=0.7, ls=(0, (2, 2)))
    a.axhline(13.9, color=RULE, lw=0.7, xmin=-0.62, xmax=1.22, clip_on=False)
    for j, (k, label) in enumerate(NAMES.items()):
        y = j + 0.55 * (j >= 14)
        x = 100 * ranking.loc[k].balanced_accuracy
        col = BEST if k == new else (INK if k == INCUMBENT else MUTED)
        w = "bold" if k in (new, INCUMBENT) else "normal"
        a.text(
            -0.046,
            y,
            label,
            ha="right",
            va="center",
            color=col,
            fontsize=7.0,
            weight=w,
            transform=a.get_yaxis_transform(),
        )
        marker = "D" if k == new else ("s" if k == INCUMBENT else "o")
        a.plot(
            x, y, marker=marker, color=col, ms=5 if k == new else 3.6, markeredgewidth=0
        )
        a.text(
            1.042,
            y,
            f"{x:.2f}",
            ha="left",
            va="center",
            fontsize=7.0,
            weight=w,
            color=col,
            transform=a.get_yaxis_transform(),
        )
    b.set(
        xlim=(-5, 15),
        xticks=np.arange(-5, 16, 5),
        ylim=(18.6, -0.6),
        yticks=range(len(people)),
        yticklabels=[f"S{i:03}" for i in people.subject],
    )
    b.axvline(0, color=INK, lw=0.85)
    for j, v in enumerate(people.change_pp):
        color = BEST if v >= 0 else LOSS
        b.hlines(j, 0, v, color=color, lw=1.2)
        b.plot(
            v, j, marker="o" if v >= 0 else "s", ms=3.7, color=color, markeredgewidth=0
        )
        b.text(
            1.03,
            j,
            f"{v:+.2f}".replace("-", "−"),
            ha="left",
            va="center",
            fontsize=6.9,
            color=color,
            transform=b.get_yaxis_transform(),
        )
    fig.add_artist(
        mpl.lines.Line2D(
            [0.022, 0.98], [0.137, 0.137], color=RULE, lw=0.7, transform=fig.transFigure
        )
    )
    fig.text(
        0.022,
        0.088,
        f"Selected vs original     {row.change_pp:+.2f} pp    (95% paired bootstrap interval  {row.change_low_pp:+.2f} to {row.change_high_pp:+.2f})",
        color=INK,
        fontsize=8.4,
        weight="bold",
    )
    fig.text(
        0.022,
        0.043,
        "Diamond = selected program.  Dashed line = original score.  Interval resamples participants and omits selection uncertainty.",
        color=MUTED,
        fontsize=6.8,
    )
    fig.savefig(out / "validation.png", dpi=400, facecolor="white")
    fig.savefig(
        out / "validation.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def main():
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
            "savefig.bbox": None,
        }
    ):
        figure()


if __name__ == "__main__":
    main()
