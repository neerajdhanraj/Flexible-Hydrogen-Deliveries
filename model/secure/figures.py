"""Compare guarded orders and rate choices with fixed supplier orders."""

from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import prepare_figure, pale_colormap
from matplotlib.patches import Rectangle, Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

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
        "axes.titlesize": 9.2,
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
        "grid.linewidth": 0.54,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.axisbelow": True,
    }
)


def get(name):
    return pd.read_csv(p / (name + ".csv"))


def save(fig, name):
    prepare_figure(fig)
    fig.savefig(p / (name + ".pdf"))
    plt.close(fig)


from compare import join

r = pd.read_csv(p.parent / "boundnew/full_rates.csv")
y = pd.read_csv(p.parent / "boundnew/full_years.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.45, 2.47), gridspec_kw=dict(width_ratios=(1, 1.31)))
fig.subplots_adjust(left=0.093, right=0.985, bottom=0.23, top=0.81, wspace=0.26)
for a in ax:
    a.grid(axis="y")
    a.tick_params(length=2.5)
for P, S, col, mark in [(4, 75, T, "o"), (5.25, 100, B, "s")]:
    j = r[(r.start == 1992) & (r.P == P)]
    ax[0].plot(j.S, j.saving / 1000, lw=1.45, marker=mark, ms=3.4, color=col, label=f"{P:g} t/h")
    j = y[(y.start != 1992) & (y.P == P) & (y.S == S)].groupby("year").saving
    d = j.agg(["min", "max", "mean"]) / 1000
    x = d.index.to_numpy() - (0.14 if P == 4 else -0.14)
    ax[1].vlines(x, d["min"], d["max"], color=col, lw=1.3, alpha=0.65)
    ax[1].scatter(
        x, d["mean"], marker=mark, s=12, color=col, zorder=3, label=f"{P:g} t/h, {S} kg/h"
    )
ax[0].legend(loc="upper left", borderpad=0.25, handlelength=1.4)
ax[0].scatter(
    100,
    r[(r.start == 1992) & (r.S == 100) & (r.P == 4)].saving / 1000,
    s=46,
    facecolor="white",
    edgecolor=O,
    zorder=5,
    lw=1.45,
)
ax[0].set(
    xlim=(-4, 106),
    ylim=(-1, 25),
    xticks=[0, 25, 50, 75, 100],
    xlabel="Reserved response (kg/h)",
    ylabel="Saving (thousand EUR/year)",
)
ax[0].set_title("a   Rates tested in 1992–2001", loc="left")
ax[1].set_title("b   Annual savings at selected rates", loc="left")
ax[1].axvspan(2017.25, 2019.7, alpha=0.6, color=L, zorder=0, lw=0)
ax[1].set(
    xlim=(2001.4, 2019.7),
    xticks=[2002, 2006, 2010, 2014, 2018],
    xlabel="Weather year",
    ylim=(
        0,
        1.42
        * y[(y.start != 1992) & (((y.P == 4) & (y.S == 75)) | ((y.P == 5.25) & (y.S == 100)))]
        .groupby("year")
        .saving.max()
        .max()
        / 1000,
    ),
)
ax[1].legend(loc="upper left", ncol=1, borderpad=0.25, labelspacing=0.23, handlelength=1)
save(fig, "ratecurve")
g, m = join()
v = pd.read_csv(p.parent / "fullcredit/final.csv")
fig, axs = plt.subplots(2, 2, figsize=(6.45, 4.55))
fig.subplots_adjust(left=0.117, right=0.989, bottom=0.18, top=0.94, hspace=0.48, wspace=0.11)
Ps = [3, 3.375, 4, 4.5, 5, 5.25, 5.6]
for i, (data, title) in enumerate(
    [
        (m[(m.margin == 0) & (m.w == 15)], "a   Original screen"),
        (g[g.w == 15], "b   Limited credit"),
        (v[v.w == 15], "c   Full credit"),
        (v[v.w == 15], "d   Full credit, regional replay"),
    ]
):
    a = axs.flat[i]
    a.set_title(title, loc="left")
    for row, (n, H) in enumerate([(n, H) for n in [120, 240] for H in (2, 3, 4)]):
        arr = data[(data.net == n) & (data.H == H)].set_index("P")
        for j, P in enumerate(Ps):
            obj = arr.loc[P]
            s = obj.S if i == 0 else obj.planS
            gain = obj.gain_old if i == 0 else (obj.transfer if i == 3 else obj.gain)
            if i == 0 and obj.status == "empty":
                label, fc, tc = "–", "#fff", M
            elif i == 0 and obj.status == "breach":
                label, fc, tc = "×", "#e4ddef", "#644288"
            elif s == 0:
                label, fc, tc = "0", "#e5edf1", N
            else:
                label, fc, tc = (
                    (f"{s:g}" if abs(s - 49.658) > 0.01 else "49.7"),
                    ("#bde4da" if gain > 0 else "#f9d8c5"),
                    ("#064c46" if gain > 0 else "#912e10"),
                )
            a.add_patch(
                Rectangle((j - 0.5, row - 0.5), 1, 1, facecolor=fc, edgecolor="white", lw=0.78)
            )
            a.text(j, row, label, ha="center", va="center", color=tc, fontsize=8.1)
    a.axhline(2.5, color=M, lw=0.65)
    a.set(
        xlim=(-0.5, 6.5),
        ylim=(5.5, -0.5),
        xticks=range(7),
        xticklabels=[f"{q:g}" for q in Ps],
        yticks=range(6),
        yticklabels=["2 h", "3 h", "4 h"] * 2 if i % 2 == 0 else [],
    )
    if i % 2 == 0:
        for y0, j in [(1, "120"), (4, "240")]:
            a.text(
                -1.96,
                y0,
                j,
                rotation=90,
                ha="center",
                va="center",
                weight="bold",
                color=M,
                fontsize=8,
            )
    a.tick_params(length=0, pad=2)
    for b in a.spines.values():
        b.set_visible(False)
fig.text(0.55, 0.086, "Emergency supply limit (t/h)", ha="center", fontsize=8.8)
fig.legend(
    handles=[
        Patch(facecolor=col, label=lab)
        for col, lab in [
            ("#bde4da", "Saving"),
            ("#f9d8c5", "Loss"),
            ("#e5edf1", "Fixed"),
            ("#e4ddef", "×  Breach"),
        ]
    ]
    + [Line2D([], [], color=M, ls="none", marker="_", label="No plan")],
    loc="lower center",
    ncol=5,
    handletextpad=0.4,
    columnspacing=1.4,
    borderpad=0.35,
)
save(fig, "guardmap")
