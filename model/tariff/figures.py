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
    fig.savefig(p / (name + ".png"), dpi=154)
    plt.close(fig)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9)
    ax.grid(axis="y")
    ax.tick_params(length=2.5)


def two(titles, height=2.7, space=0.30, left=0.094):
    fig, axs = plt.subplots(1, 2, figsize=(6.55, height))
    fig.subplots_adjust(left=left, right=0.982, top=0.815, bottom=0.225, wspace=space)
    for ax, t in zip(axs, titles):
        style(ax, t)
    return fig, axs


q = get("envelope")
z = get("selection")
fig, (a, b) = two(
    ["a   Response selected at each fee", "b   Savings at the reference fee"], height=2.79
)
for i, col, ls in [(1, B, "--"), (0, T, "-"), (3, O, ":")]:
    g = q[q.case == i].sort_values("low")
    a.step(
        np.r_[g.low, 470],
        np.r_[g.S, 0],
        where="post",
        color=col,
        ls=ls,
        label=str(int(z[z.case == i].delay.iloc[0])) + " min",
        lw=1.5,
    )
a.set(
    xlim=(-7, 470),
    ylim=(-3, 112),
    xticks=[0, 100, 200, 300, 400],
    yticks=[0, 25, 50, 75, 100],
    xlabel="Annual fee (EUR per kg/h)",
    ylabel="Reserved response (kg/h)",
)
a.axvspan(72.1846, 133.0986, color=T, alpha=0.10, lw=0)
a.plot([100], [75], marker="o", mec="white", ms=6, color=T)
a.legend(loc="upper right", borderaxespad=0.2, labelspacing=0.28, handlelength=1.6)
x = z.query("case<=3 and fee==100 and setup==0").sort_values("delay")
for c, l, col, mark in [("gain", "2002–2016", T, "o"), ("transfer", "2018–2019", B, "s")]:
    b.plot(
        x.delay, x[c] / 1000, color=col, label=l, marker=mark, ls="-" if c == "gain" else "--", ms=4
    )
b.set(
    xlim=(-3, 48),
    xticks=[0, 15, 30, 45],
    ylim=(0, 25),
    yticks=[0, 5, 10, 15, 20, 25],
    xlabel="Response delay (min)",
    ylabel="Saving (thousand EUR/year)",
)
b.legend(loc="lower left", borderaxespad=0.12, labelspacing=0.28)
save(fig, "tariffs")
q = get("quota_curve")
fig, (a, b) = two(["a   240 nodes, 2002–2016", "b   635 sites, 2010–2017"], height=2.82, space=0.18)
for ax, year, net in [(a, 2002, 240), (b, 2010, 635)]:
    for i, (mode, s, l, col, ls) in enumerate(
        [
            ("static", 0, "Fixed injection limit", O, "-."),
            ("full", 0, "Fixed delivery", B, "--"),
            ("full", 75, "75 kg/h response", T, "-"),
        ]
    ):
        t = q[
            (q.start == year) & (q.net == net) & (q["mode"] == mode) & (q.S == s) & q.available
        ].sort_values("Q")
        ax.plot(t.Q, t.maxneed, color=col, ls=ls, label=l)
        e = t[(t.Q > 10) & (t.Q < 10.5)].iloc[0]
        ax.plot(e.Q, e.maxneed, marker=["^", "s", "o"][i], mec="white", mew=0.5, ms=5, color=col)
    ax.axvline(10.396458, color=M, lw=0.75, ls=":", zorder=0)
    ax.set(
        xlim=(-0.6, 40.5),
        ylim=(-3, 121),
        xticks=[0, 10, 20, 30, 40],
        yticks=[0, 30, 60, 90, 120],
        xlabel="Daily emergency allowance (t)",
    )
a.set_ylabel("Required reserve (t)")
a.legend(loc="upper right", borderpad=0.24, handlelength=2.1, labelspacing=0.32)
save(fig, "volume")
z = (
    get("alternatives")
    .query("start==2010 and rule=='full'")
    .pivot(index="net", columns="S", values="mean")
)
x = get("alternatives").query("start==2010 and rule=='full' and S==75").set_index("net")
u = (z[0] - z[75]) / 1000
v = x.vs_static / 1000
a0 = (
    pd.read_csv(p.parent / "spatial/comparison.csv")
    .query("start==2010 and case=='selected' and H==2 and P==5.25")
    .set_index("net")
)
assert np.allclose(a0.gain, u * 1000)
fig, (a, b) = two(
    ["a   Same ordering rule", "b   Fixed injection limit instead"],
    height=2.68,
    space=0.115,
    left=0.102,
)
for ax, series in [(a, u), (b, v)]:
    ax.axhline(0, lw=0.85, color=N)
    ax.set(
        ylim=(-38, 28),
        yticks=[-30, -20, -10, 0, 10, 20],
        xlim=(-0.5, 2.5),
        xticks=[0, 1, 2],
        xticklabels=["120 nodes", "240 nodes", "635 sites"],
    )
    ax.tick_params(axis="x", pad=4, length=0)
    for i, net in enumerate([120, 240, 635]):
        val = series.loc[net]
        ax.bar(i, val, 0.50, fc=T if val >= 0 else O, ec="none", zorder=2)
        ax.text(
            i,
            val + (1.5 if val >= 0 else -1.5),
            f"{val:+.1f}".replace("-", "−"),
            fontsize=8.4,
            va="bottom" if val > 0 else "top",
            ha="center",
            color=N,
        )
a.set_ylabel("Saving (thousand EUR/year)")
b.tick_params(labelleft=False, length=0)
fig.subplots_adjust(bottom=0.14)
save(fig, "comparators")
