"""Publication figures, all from exported predictions, profiles and validation ledgers."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
D = Path("figures")
D.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "shin42",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "axes.labelpad": 4,
        "axes.titlepad": 9,
        "legend.frameon": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "text.color": "#1B3344",
        "axes.labelcolor": "#1B3344",
        "xtick.color": "#405567",
        "ytick.color": "#405567",
        "axes.edgecolor": "#8396A4",
    }
)
INK = "#1B3344"
TEAL = "#007B73"
AMBER = "#B4571C"
SLATE = "#687C90"
BLUE = "#395F9E"
FAINT = "#E0E7EB"
METHOD = {
    "HL": "HL, unrestricted",
    "HL1": "HL, 1 KB",
    "HL5": "HL, 5 KB",
    "HL20": "HL, 20 KB",
    "Random": "Random search",
    "LogMDM": "Log-Euclidean MDM",
    "eeg_svm": "Band power + SVM",
    "eeg_tangent": "Tangent + logistic",
    "eegnet": "EEGNet",
    "deep": "DeepConvNet",
    "shallow": "ShallowConvNet",
    "eegnex": "EEGNeX",
    "eeg_conformer": "EEG Conformer",
}


def color(m):
    if m.startswith("HL"):
        return TEAL
    if m == "Random":
        return AMBER
    return (
        SLATE if m in ["CSP-LDA", "FBCSP", "LogMDM", "eeg_svm", "eeg_tangent"] else BLUE
    )


summary = pd.read_csv(R / "summary.csv").set_index(["protocol", "method"])
subjects = pd.read_csv(R / "subjects.csv")
folds = pd.read_csv(R / "fold_metrics.csv")
deploy = pd.read_csv(R / "deployments.csv")
rng = np.random.default_rng(37)


def canvas(h):
    return plt.figure(figsize=(180 / 25.4, h / 25.4))


def title(ax, letter, heading, offset=-0.085):
    ax.set_title(heading, loc="left", fontweight="bold", fontsize=8)
    ax.annotate(
        letter,
        xy=(offset, 1),
        xycoords="axes fraction",
        xytext=(0, 9),
        textcoords="offset points",
        weight="bold",
        fontsize=9.5,
    )


def save(fig, name):
    for fmt in ("svg", "pdf", "png"):
        meta = (
            {"Date": None}
            if fmt == "svg"
            else ({"CreationDate": None} if fmt == "pdf" else {})
        )
        fig.savefig(D / f"{name}.{fmt}", dpi=300, metadata=meta)
    fig.savefig(Path(".local") / f"{name}.png", dpi=145)
    svg = D / f"{name}.svg"
    clean = "\n".join(
        line.rstrip() for line in svg.read_text(encoding="utf8").splitlines()
    )
    svg.write_bytes((clean + "\n").encode())
    plt.close(fig)


def dot(ax, y, r, c, marker="o"):
    ax.plot([100 * r.low, 100 * r.high], [y, y], lw=1.3, c=c, solid_capstyle="round")
    ax.plot(100 * r.accuracy, y, marker, mec="white", mew=0.5, ms=5.1, c=c)


def compare():
    fig = canvas(112)
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(left=0.205, right=0.934, bottom=0.145, top=0.88, wspace=0.29)
    order = [
        "HL",
        "HL1",
        "HL5",
        "HL20",
        "Random",
        "eegnex",
        "deep",
        "eegnet",
        "shallow",
        "eeg_conformer",
        "CSP-LDA",
        "FBCSP",
        "LogMDM",
        "eeg_svm",
        "eeg_tangent",
    ]
    pair = pd.read_csv(R / "paired.csv").set_index("other")
    for ax in (a, b):
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        for y in [4.5, 9.5]:
            ax.axhline(y, c=FAINT, lw=0.8, zorder=-1)
    a.set_xlim(43, 82)
    a.set_xticks([45, 50, 55, 60, 65, 70, 75])
    a.axvline(50, ls="--", c=SLATE, lw=0.65)
    a.set_yticks(range(len(order)), [METHOD.get(m, m) for m in order])
    a.set_xlabel("Test accuracy (%)")
    b.set_xlim(-6, 20)
    b.set_xticks([-5, 0, 5, 10, 15, 20])
    b.set_yticks([])
    b.axvline(0, c=SLATE, lw=0.75, ls="--")
    b.set_xlabel("Paired difference (percentage points)")
    title(a, "a", "Five-fold test performance", -0.47)
    title(b, "b", "Unrestricted HL minus comparator", -0.13)
    for j, m in enumerate(order):
        c = color(m)
        r = summary.loc["across", m]
        dot(a, j, r, c)
        a.text(
            81,
            j,
            f"{r.accuracy * 100:.2f}",
            color=c,
            va="center",
            ha="right",
            weight="bold" if m.startswith("HL") else "normal",
        )
        if m in pair.index:
            t = pair.loc[m]
            dot(b, j, t.rename({"delta": "accuracy"}), c, "D")
            b.text(21, j, f"{t.delta * 100:+.2f}", va="center", color=c)
    b.text(
        0.32,
        0.89,
        "11 paired contrasts\n29 participants\n95% bootstrap intervals",
        transform=b.transAxes,
        va="center",
        linespacing=1.5,
        color=SLATE,
    )
    save(fig, "comparison")


def search():
    fig = canvas(132)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 0.98],
        left=0.095,
        right=0.963,
        bottom=0.113,
        top=0.905,
        hspace=0.57,
        wspace=0.29,
    )
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    title(a, "a", "Best validation score after each program evaluation", -0.077)
    title(b, "b", "Payload and test accuracy", -0.16)
    title(c, "c", "Latency and test accuracy", -0.16)
    p = pd.concat(
        [pd.read_csv(R / f"fold{i}/profile.csv").assign(fold=i) for i in range(5)]
    )
    p = p[p.arm.isin(["evolution", "random"])].copy()
    p["best"] = p.groupby(["fold", "arm"]).ba.cummax()
    p.to_csv(R / "trajectory.csv", index=False)
    for x in (48, 88):
        a.axvline(x, color="#B6C6CE", lw=0.75, ls="--")
    for x, t in [(24, "48 single operators"), (68, "40 pairs"), (108, "40 triples")]:
        a.text(x, 78.5, t, ha="center", color=SLATE)
    for arm, col, label, style in [
        ("evolution", TEAL, "Evolution", "-"),
        ("random", AMBER, "Random", "--"),
    ]:
        v = p[p.arm == arm].groupby("id").best.mean() * 100
        a.step(v.index + 1, v, where="post", color=col, lw=1.6, ls=style, label=label)
        a.text(
            130, v.iloc[-1], f"{v.iloc[-1]:.2f}%", color=col, weight="bold", va="center"
        )
    a.set(
        xlim=(1, 143),
        ylim=(62, 80),
        xticks=[1, 16, 32, 48, 64, 80, 88, 104, 120, 128],
        yticks=[62, 66, 70, 74, 78],
        xlabel="Validation calls per fold",
        ylabel="Balanced accuracy (%)",
    )
    a.legend(loc="lower right", ncols=2)
    d = deploy.groupby("method")[["bytes", "ms"]].mean()
    names = {
        "HL1": "1 KB",
        "HL5": "5 KB",
        "HL": "20 KB / open",
        "Random": "Random",
        "CSP-LDA": "CSP-LDA",
        "FBCSP": "FBCSP",
        "LogMDM": "MDM",
    }
    for ax, col in [(b, "bytes"), (c, "ms")]:
        ax.set_ylim(58, 71)
        ax.set_yticks([58, 61, 64, 67, 70])
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(axis="y", color=FAINT, lw=0.6, zorder=-2)
        if ax == b:
            ax.set_xscale("log")
            ax.set_xlim(0.5, 24)
            ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
            ax.set_xlabel("Mean program size (KB, log scale)")
        else:
            ax.set_xlim(0.16, 0.63)
            ax.set_xlabel("Mean single-trial latency (ms)")
        for m, label in names.items():
            x = d.loc[m, col] / (1000 if ax == b else 1)
            y = summary.loc["across", m].accuracy * 100
            ax.plot(
                x,
                y,
                "o" if m.startswith("HL") else "D",
                ms=5,
                c=color(m),
                mec="white",
                mew=0.4,
            )
            off = {
                "HL1": (4, 4),
                "HL": (5, 1),
                "HL5": (4, 2),
                "Random": (4, 3),
                "CSP-LDA": (4, -7),
                "FBCSP": (-30, 4),
                "LogMDM": (-4, -8),
            }[m]
            ax.annotate(
                label,
                (x, y),
                xytext=off,
                textcoords="offset points",
                fontsize=6.5,
                color=color(m),
            )
    save(fig, "search")


def generalization():
    fig = canvas(123)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.162,
        right=0.96,
        top=0.905,
        bottom=0.12,
        hspace=0.61,
        wspace=0.6,
        height_ratios=[1.2, 1],
    )
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    title(a, "a", "Individual test scores by held-out fold", -0.175)
    title(b, "b", "Same eight trials per person", -0.455)
    title(c, "c", "Time masking and refitting", -0.46)
    u = subjects[subjects.protocol == "across"].pivot(
        index=["fold", "subject"], columns="method", values="accuracy"
    )
    for j, (f, sid) in enumerate(u.index):
        a.plot(
            [j, j],
            [100 * u.loc[(f, sid), "HL"], 100 * u.loc[(f, sid), "eegnex"]],
            c="#B6C6CE",
            lw=0.85,
            zorder=1,
        )
    for m, k in [("HL", "o"), ("eegnex", "^")]:
        a.scatter(
            np.arange(len(u)),
            u[m] * 100,
            marker=k,
            color=color(m),
            s=16,
            edgecolors="white",
            linewidths=0.35,
            label=METHOD[m],
            zorder=2,
        )
    for x in [5.5, 11.5, 17.5, 23.5]:
        a.axvline(x, color=FAINT, lw=0.8, zorder=-1)
    a.axhline(50, c=SLATE, ls="--", lw=0.6, zorder=-2)
    a.set(
        xlim=(-0.6, 28.6),
        ylim=(38, 102),
        ylabel="Test accuracy (%)",
        xlabel="Participant ID",
        xticks=np.arange(len(u)),
        xticklabels=[i[1:] for _, i in u.index],
        yticks=[40, 50, 60, 70, 80, 90, 100],
    )
    a.tick_params(axis="x", labelsize=6)
    a.legend(ncols=2, loc="upper right", fontsize=6.4)
    for ax, items in [
        (
            b,
            [
                ("matched_within", "HL", "Within run"),
                ("matched_run", "HL", "Across runs"),
                ("matched_across", "HL", "Unseen person"),
            ],
        ),
        (
            c,
            [
                ("across", "HL", "Full epoch"),
                ("ablation", "active", "0 to 10 s"),
                ("ablation", "sustained", "2 to 10 s"),
                ("ablation", "pre", "−2 to 0 s"),
            ],
        ),
    ]:
        for j, (protocol, m, label) in enumerate(items):
            r = summary.loc[protocol, m]
            dot(ax, j, r, TEAL if m == "HL" else SLATE)
            ax.text(78, j, f"{r.accuracy * 100:.1f}", ha="right", va="center")
        ax.set(
            xlim=(46, 79),
            ylim=(len(items) - 0.5, -0.5),
            xticks=[50, 60, 70],
            yticks=range(len(items)),
            yticklabels=[v[2] for v in items],
            xlabel="Test accuracy (%)",
        )
        ax.axvline(50, color=SLATE, ls="--", lw=0.6, zorder=-2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4)
    save(fig, "generalization")


def diagnostics():
    fig = canvas(125)
    gs = fig.add_gridspec(
        2, 2, left=0.102, right=0.952, top=0.905, bottom=0.112, hspace=0.67, wspace=0.34
    )
    a, b, c, d = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    title(a, "a", "Motor asymmetry in training data", -0.18)
    title(b, "b", "Fold 0 validation frontier", -0.18)
    title(c, "c", "Fold 0 feedback and transfer to test", -0.18)
    title(d, "d", "Zero-shot transfer to EEGMMIDB", -0.18)
    raw = pd.read_csv(R / "development_effect.csv")
    X = raw.iloc[:20][[f"hz{i}" for i in range(1, 41)]].to_numpy()
    hz = np.arange(1, 41)
    boot = np.random.default_rng(923).choice(20, (5000, 20))
    lo, hi = np.quantile(X[boot].mean(1), [0.025, 0.975], axis=0)
    a.fill_between(hz, lo, hi, fc="#D4E8E7", lw=0)
    a.axhline(0, lw=0.6, color=SLATE, ls="--")
    a.plot(hz, X.mean(0), lw=1.25, color=TEAL)
    a.set(xlim=(1, 40), xlabel="Frequency (Hz)", ylabel="Signed log-power ratio")
    for t in [12, 23]:
        a.annotate(
            str(t) + " Hz",
            (t, X.mean(0)[t - 1]),
            xytext=(3, -9),
            textcoords="offset points",
            fontsize=6,
            color=TEAL,
        )
    p = pd.read_csv(R / "fold0/profile.csv").query("arm=='evolution'")
    b.scatter(p.bytes / 1000, 100 * p.ba, color="#C2CED7", s=8, edgecolor="none")
    q = p[p.pareto]
    b.scatter(
        q.bytes / 1000,
        q.ba * 100,
        s=13,
        c=TEAL,
        edgecolor="white",
        lw=0.35,
        label="Non-dominated",
    )
    b.set_xscale("log")
    b.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    b.set(xlabel="Program size (KB, log scale)", ylabel="Validation accuracy (%)")
    b.legend(loc="lower right", fontsize=6.5)
    for test, label, col, symbol in [
        (False, "Validation, 3 people", AMBER, "o"),
        (True, "Test, 6 people", TEAL, "s"),
    ]:
        names = ["HL", "R1", "Manual"]
        v = [
            summary.loc["supplement", m].accuracy
            if test
            else deploy.query("fold==0 and method==@m").validation_ba.iloc[0]
            for m in names
        ]
        c.plot(
            [0, 1, 2],
            np.array(v) * 100,
            marker=symbol,
            label=label,
            color=col,
            lw=1,
            ms=4,
        )
    c.set(
        xticks=[0, 1, 2],
        xticklabels=["Automatic", "Curvature", "+ Recovery"],
        ylim=(65, 90),
        xlim=(-0.23, 2.2),
        ylabel="Accuracy (%)",
    )
    c.legend(loc="center", ncols=2, fontsize=6, handlelength=1.2, columnspacing=1.2)
    data = 100 * subjects.query("protocol=='external'").accuracy
    d.hist(data, bins=np.arange(20, 106, 5), color="#ADC7D3", ec="white", lw=0.6)
    d.axvline(50, color=SLATE, lw=0.8, ls="--")
    d.axvline(data.mean(), color=TEAL, lw=1.3)
    d.text(
        0.98,
        0.91,
        f"n = {len(data)}\nMean {data.mean():.2f}%",
        ha="right",
        va="top",
        transform=d.transAxes,
        color=TEAL,
    )
    d.set(xlabel="Individual accuracy (%)", ylabel="Participants", xlim=(20, 101))
    save(fig, "diagnostics")


if __name__ == "__main__":
    Path(".local").mkdir(exist_ok=True)
    compare()
    search()
    generalization()

    diagnostics()
