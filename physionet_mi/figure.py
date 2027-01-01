"""Main figure and a separate count/recall matrix. Render from released CSV only."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
R = HERE / "results"
D = HERE / "figures"
INK = "#132F40"
STEEL = "#586D7A"
LINE = "#D4DFE4"
GREEN = "#007764"
BLUE = "#486095"
RUST = "#AB561F"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "font.weight": "normal",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": LINE,
        "xtick.color": STEEL,
        "ytick.color": STEEL,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "xtick.major.size": 2.4,
        "ytick.major.size": 0,
        "xtick.major.width": 0.5,
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    D.mkdir(exist_ok=True)
    fig.savefig(D / f"{name}.png", dpi=400, facecolor="white")
    fig.savefig(D / f"{name}.pdf", metadata={"CreationDate": None})
    scratch = HERE.parent / ".local"
    scratch.mkdir(exist_ok=True)
    fig.savefig(scratch / f"mi-{name}.png", dpi=165)
    plt.close(fig)


def main():
    ref = pd.read_csv(R / "comparison.csv")
    sub = pd.read_csv(R / "subjects.csv")
    meas = ref.iloc[0]
    fig = plt.figure(figsize=(180 / 25.4, 112 / 25.4))

    def txt(x, y, s, size=7, c=INK, bold=False, **kwargs):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    txt(0.037, 0.925, "Four-class motor imagery on PhysioNet-MI", 12.8, bold=True)
    txt(
        0.038,
        0.874,
        "64 EEG channels    /    4 s windows    /    200 Hz    /    109 participants",
        7.5,
        STEEL,
    )
    txt(
        0.963,
        0.926,
        f"{100 * meas.balanced_accuracy:.2f}%",
        14.5,
        GREEN,
        True,
        ha="right",
    )
    txt(0.963, 0.874, "EEG-HL balanced accuracy", 7.3, GREEN, ha="right")
    fig.add_artist(
        plt.Line2D(
            [0.038, 0.962],
            [0.848, 0.848],
            transform=fig.transFigure,
            color=LINE,
            lw=0.8,
        )
    )
    txt(0.038, 0.79, "a", 10, bold=True)
    txt(0.066, 0.79, "Measured and reported results", 8.7, bold=True)
    txt(0.647, 0.79, "b", 10, bold=True)
    txt(0.676, 0.79, "EEG-HL by participant", 8.7, bold=True)
    ax = fig.add_axes([0.246, 0.255, 0.282, 0.455])
    ax.set(
        xlim=(25, 75), ylim=(-0.55, 4.55), xticks=[25, 35, 45, 55, 65, 75], yticks=[]
    )
    ax.set_xlabel("Balanced accuracy (%)", labelpad=4)
    ax.grid(axis="x", color=LINE, lw=0.5, alpha=0.85)
    ax.set_axisbelow(True)
    ax.axvspan(25, 75, ymin=4.04 / 5.1, ymax=1, color="#E8F5F1", zorder=-2)
    for y in [3.5, 1.5]:
        ax.axhline(y, color=LINE, lw=0.6)
    for i, row in ref.iterrows():
        val = 100 * row.balanced_accuracy
        y = 4 - i
        yp = 0.255 + 0.455 * (y + 0.55) / 5.10
        c, mark = [(GREEN, "o"), (BLUE, "s"), (BLUE, "s"), (RUST, "D"), (RUST, "D")][i]
        title = row.model + ("" if i == 0 else " [1]" if i < 3 else " [2]")
        txt(0.043, yp + 0.006, title, 7.35, c, True)
        txt(
            0.043, yp - 0.027, ("Measured here" if i == 0 else row.training), 6.7, STEEL
        )
        txt(
            0.60,
            yp + (0.005 if i < 3 else -0.008),
            f"{val:.2f}",
            7.8,
            c,
            True,
            ha="right",
        )
        if i == 0:
            txt(
                0.607,
                yp - 0.026,
                f"{100 * row.ba_ci95_low:.2f}–{100 * row.ba_ci95_high:.2f}",
                6.15,
                STEEL,
                ha="right",
            )
            bounds = (100 * row.ba_ci95_low, 100 * row.ba_ci95_high)
        elif np.isfinite(row.reported_sd):
            txt(
                0.60,
                yp - 0.026,
                f"± {100 * row.reported_sd:.2f}",
                6.3,
                STEEL,
                ha="right",
            )
            bounds = (val - 100 * row.reported_sd, val + 100 * row.reported_sd)
        else:
            bounds = None
        if bounds:
            ax.plot(bounds, [y, y], color=c, lw=1.6, zorder=2)
            ax.vlines(bounds, y - 0.105, y + 0.105, color=c, lw=0.9, zorder=2)
        ax.plot(
            val,
            y,
            mark,
            ms=5.5 if i == 0 else 3.1 if i < 3 else 4.4,
            color=c,
            mec="white",
            mew=0.5,
            zorder=3,
        )
    txt(0.043, 0.733, "MODEL  /  SETTING", 6.2, STEEL, True)
    txt(0.60, 0.733, "BA (%)", 6.2, STEEL, True, ha="right")
    txt(0.655, 0.733, "20 held-out participants   ·   1,803 trials", 6.8, STEEL)
    bx = fig.add_axes([0.705, 0.255, 0.255, 0.455])
    xb = 100 * sub.balanced_accuracy.to_numpy()
    yy = np.arange(len(xb))
    bx.set(
        xlim=(25, 100),
        ylim=(19.65, -0.65),
        yticks=yy,
        yticklabels=[f"{s:03}" for s in sub.subject],
        xticks=[25, 50, 75, 100],
        xlabel="Balanced accuracy (%)",
    )
    bx.tick_params(axis="y", labelsize=5.75, pad=3)
    bx.xaxis.labelpad = 4
    bx.grid(axis="x", color=LINE, lw=0.5)
    bx.hlines(yy, 25, xb, color="#A2CFC6", lw=0.95, zorder=2)
    bx.scatter(xb, yy, s=10, c=GREEN, edgecolor="white", lw=0.35, zorder=4)
    bx.axvline(
        100 * meas.balanced_accuracy, color=INK, ls=(0, (2, 2)), lw=0.8, zorder=3
    )
    fig.add_artist(
        plt.Line2D(
            [0.038, 0.962],
            [0.143, 0.143],
            transform=fig.transFigure,
            color=LINE,
            lw=0.8,
        )
    )
    txt(0.038, 0.105, "EEG-HL", 6.7, GREEN, True)
    txt(
        0.118,
        0.105,
        "Fixed 70 / 19 / 20 split. Whiskers show a 95% participant bootstrap CI. Dashed line marks pooled BA.",
        6.6,
    )
    txt(0.038, 0.068, "[1]  REVE", 6.7, BLUE, True)
    txt(
        0.118,
        0.068,
        "El Ouahidi et al., NeurIPS 2025, Table 3. Same subject split. Published mean ± SD.",
        6.6,
    )
    txt(0.038, 0.031, "[2]  MIND", 6.7, RUST, True)
    txt(
        0.118,
        0.031,
        "Chen et al., arXiv:2612.24072, Table 3. Random subject-disjoint split. No SD reported.",
        6.6,
    )
    save(fig, "physionet_mi")


def confusion():
    table = pd.read_csv(R / "confusion.csv", index_col=0)
    mat = table.to_numpy()
    portion = mat / mat.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(105 / 25.4, 87 / 25.4))
    fig.subplots_adjust(left=0.24, right=0.96, bottom=0.17, top=0.87)
    ax.imshow(
        portion,
        cmap=LinearSegmentedColormap.from_list("eeg", ["#F3F7F8", "#007564"]),
        vmin=0,
        vmax=0.72,
        aspect="auto",
    )
    for j in range(4):
        for i in range(4):
            ax.text(
                i,
                j,
                f"{mat[j, i]}\n{portion[j, i] * 100:.1f}%",
                color="white" if i == j else INK,
                weight="bold" if i == j else "normal",
                ha="center",
                va="center",
                fontsize=8,
                linespacing=1.42,
            )
    ax.set(
        xticks=range(4),
        xticklabels=table.columns,
        yticks=range(4),
        yticklabels=table.index,
        xlabel="Predicted class",
        ylabel="True class",
    )
    ax.set_title("EEG-HL   /   Test counts and row percentages", fontsize=8.7, pad=9)
    for t in [0.5, 1.5, 2.5]:
        ax.axvline(t, color="white", lw=1.5)
        ax.axhline(t, color="white", lw=1.5)
    save(fig, "confusion")


if __name__ == "__main__":
    main()
    confusion()
