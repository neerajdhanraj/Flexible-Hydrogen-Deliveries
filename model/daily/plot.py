from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import prepare_figure, pale_colormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

p = Path(__file__).resolve().parent
N, T, O, B, M, G, L = "#162F45", "#007C78", "#B64A21", "#35639D", "#557286", "#D6E1E6", "#E2ECEF"
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "pdf.fonttype": 42,
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8CA2AC",
        "axes.linewidth": 0.62,
        "axes.labelcolor": "black",
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.titlecolor": "black",
        "axes.titlepad": 7,
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.frameon": False,
        "legend.fontsize": 8.15,
        "legend.handlelength": 1.6,
        "grid.color": G,
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.axisbelow": True,
    }
)


def get(a):
    return pd.read_csv(p / (a + ".csv"))


def save(f, n):
    prepare_figure(f)
    f.savefig(p / (n + ".pdf"))
    f.savefig(p / (n + ".png"), dpi=156)
    plt.close(f)


def map_plot():
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.55, 4.98), gridspec_kw={"height_ratios": [1.13, 1]})
    fig.subplots_adjust(left=0.242, right=0.967, bottom=0.097, top=0.839, hspace=1.12)
    rows = [(2002, 240), (2010, 120), (2010, 240), (2010, 635)]
    labels = ["240  |  2002–2016", "120  |  2010–2017", "240  |  2010–2017", "635  |  2010–2017"]
    c = get("comparison").query("10<V<11 and plan=='flex75'")
    for ax in [a, b]:
        ax.set(yticks=range(4), yticklabels=labels, ylim=(3.55, -0.55))
        ax.tick_params(axis="x", length=2, pad=3)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.axhline(0.5, color="#ADC1CA", lw=0.55, ls="--")
    legend = []
    a.set(
        xlim=(-35, 65),
        xticks=[-30, -15, 0, 15, 30, 45, 60],
        xlabel="Annual saving over fixed delivery (thousand EUR)",
    )
    a.axvline(0, color=N, lw=0.9)
    for i, (t, n) in enumerate(rows):
        vals = []
        for j, (r, m, label, col, mk) in enumerate(
            [
                (0, "both", "Existing reserve", O, "s"),
                (1, "surplus", "New, surplus refill", B, "D"),
                (1, "both", "New, either refill rule", T, "o"),
            ]
        ):
            v = c[(c.start == t) & (c.net == n) & (c.rate == r) & (c.menu == m)].gain.iloc[0] / 1000
            vals.append(v)
            (ln,) = a.plot(
                v,
                i + (j - 1) * 0.19,
                marker=mk,
                color=col,
                ms=5.2,
                mew=0.45,
                mec="white",
                ls="",
                label=label,
                zorder=4,
            )
            if i == 0:
                legend.append(ln)
        a.hlines(i, min(vals), max(vals), color="#AEC3CD", lw=0.7)
    fig.text(
        0.04,
        0.96,
        "a   Value of the 75 kg/h response under three reserve arrangements",
        weight="bold",
        fontsize=9.35,
    )
    fig.legend(
        handles=legend,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.937),
        columnspacing=1.8,
        handletextpad=0.3,
    )
    v = get("intervals")
    cols = {"flex75": T, "flex100": B, "cap": "#EBBE70", "regular": "#EBBE70"}
    for j, (t, n) in enumerate(rows):
        q = v[(v.start == t) & (v.net == n)]
        for s in q.itertuples():
            b.barh(j, s.right - s.left, height=0.61, left=s.left, color=cols[s.winner], lw=0)
    b.set(xlim=(0, 70), xticks=range(0, 71, 10), xlabel="Existing spare volume (t)")
    fig.text(
        0.04,
        0.455,
        "b   Least-cost contract as spare storage increases",
        weight="bold",
        fontsize=9.35,
    )
    fig.legend(
        handles=[
            Patch(fc=cols[k], label=l)
            for k, l in [("cap", "Fixed delivery"), ("flex75", "75 kg/h"), ("flex100", "100 kg/h")]
        ],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.438),
        ncols=3,
        columnspacing=2.1,
    )
    save(fig, "capacity")


if __name__ == "__main__":
    map_plot()


def design():
    a = get("plans").query("start==2002 and valid==True").copy()
    a["response"] = a.S > 0
    q = a.sort_values("total").drop_duplicates(["response", "H"]).sort_values("H")
    d = get("initial").query("seed>1000")
    m = d.groupby(["S", "stock"]).ok.apply(lambda x: int((~x).sum()))
    f, (ax, bx) = plt.subplots(1, 2, figsize=(6.55, 2.86))
    f.subplots_adjust(left=0.084, right=0.98, bottom=0.185, top=0.735, wspace=0.3)
    for z, label in [
        (ax, "a   Buffer and reserve volume"),
        (bx, "b   Sensitivity to opening stock"),
    ]:
        z.grid(axis="y")
        z.set_title(label, loc="left")
        z.tick_params(length=2, pad=3)
    ax.axvspan(5.7, 6.3, color=T, alpha=0.1, lw=0)
    for i, c, marker, name in [(0, B, "s", "Fixed delivery"), (1, T, "o", "Flexible delivery")]:
        sub = q[q.response == bool(i)]
        ax.plot(
            sub.H,
            sub.K,
            color=c,
            ls="--" if i == 0 else "-",
            marker=marker,
            ms=4.3,
            mec="white",
            mew=0.4,
            label=name,
        )
        loc = np.arange(4) + (i - 0.5) * 0.34
        v = m.loc[100 * i].values
        bx.bar(loc, v, width=0.31, color=c)
        for k, y in zip(loc, v):
            bx.text(k, y + 0.14, str(y), fontsize=8.1, color=c, ha="center")
    ax.set(
        xticks=range(2, 9),
        xlabel="Ordinary buffer (h)",
        ylabel="Required reserve (t)",
        ylim=(-0.1, 10),
        yticks=[0, 2, 4, 6, 8, 10],
    )
    bx.set(
        xticks=range(4),
        xticklabels=[24, 48, 72, 168],
        ylabel="Failures in 50 histories",
        xlabel="Cavern stock (h of delivery)",
        yticks=[0, 2, 4, 6, 8],
        ylim=(0, 8.4),
    )
    f.legend(
        *ax.get_legend_handles_labels(), loc="upper center", ncols=2, bbox_to_anchor=(0.525, 1.005)
    )
    save(f, "design")


if __name__ == "__main__":
    design()
