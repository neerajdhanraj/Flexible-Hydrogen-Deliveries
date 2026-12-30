"""Draw the electricity network, part-load and resolution comparisons (Figs. 1–3)."""

import json

import matplotlib as mpl
import numpy as np
import pandas as pd
from power import CASES, DATA, GAP, ROOT, annual, load, sites

mpl.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import prepare_figure, pale_colormap
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D as Line
from matplotlib.patches import Patch

dest = ROOT / "figures"
dest.mkdir(exist_ok=True)
N, T, O, M, D, G, L = "#162F45", "#007C78", "#B64A21", "#35639D", "#557286", "#D6E1E6", "#E2ECEF"
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "pdf.fonttype": 42,
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.edgecolor": "#8CA2AC",
        "axes.labelcolor": "black",
        "axes.linewidth": 0.65,
        "axes.titlecolor": "black",
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "axes.labelsize": 8.8,
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
        "lines.markersize": 4,
        "lines.linewidth": 1.5,
        "grid.color": G,
        "grid.linewidth": 0.54,
        "axes.unicode_minus": True,
    }
)


def output(fig, name):
    prepare_figure(fig)
    fig.savefig(dest / (name + ".pdf"), metadata={"Title": name})
    plt.close(fig)


def title(ax, t, grid="y"):
    ax.set_title(t, loc="left")
    if grid:
        ax.grid(axis=grid)


def geography(fig):
    # Project the two country outlines and electrical network into the map frame.
    ax = fig.add_axes(
        [6.0557950428 / 466.56, 20 / 260.64, 188.8884099144 / 466.56, 218.64 / 260.64]
    )
    ax.set(xlim=(2.64, 18.35), ylim=(47, 58.07))
    ax.axis("off")
    for code, face in [("de", "#EDF3F6"), ("dk", "#D6ECE9")]:
        outline = json.loads((DATA / f"{code}_border.geojson").read_text())
        for region in outline["coordinates"]:
            ax.fill(*np.asarray(region[0]).T, fc=face, ec="#88A8B4", lw=0.48, zorder=1)

    xy = pd.read_csv(DATA / "nodes120.csv")[["x", "y"]].to_numpy()
    ends = pd.read_csv(DATA / "branches120.csv")[["i", "j"]].to_numpy()
    ax.add_collection(LineCollection(xy[ends], color="#7897A8", linewidths=0.69, zorder=2))
    ax.scatter(*xy.T, s=6.5, color=N, ec="white", lw=0.27, zorder=3)
    landfalls = np.array([[9.38, 54.77], [12.2, 54.12]])
    ix = np.argmin((((xy[:, None, :] - landfalls) * [70, 111]) ** 2).sum(axis=2), axis=0)
    zones = np.array([[9.4, 56.12], [11.83, 55.56]])
    routes = [[xy[ix[j]], zones[j]] for j in (0, 1)] + [zones]
    ax.add_collection(LineCollection(routes, lw=1.6, color=T, zorder=4))
    ax.scatter(*xy[ix].T, s=16, ec="white", lw=0.55, color=T, zorder=5)
    ax.scatter(*zones.T, s=30, marker="s", ec="white", lw=0.55, color=T, zorder=6)
    ax.scatter(
        [7.32, 7.07, 12.02], [52.48, 52.15, 51.32], s=30, color=O, ec="white", lw=0.65, zorder=7
    )
    # Keep map labels as editable text in the generated vector figure.
    for label, position, text_position, alignment in [
        ("DK1", (9.4, 56.12), (5.75, 57.12), "center"),
        ("DK2", (11.83, 55.56), (14.4, 56.65), "center"),
        ("Lingen", (7.32, 52.48), (4.55, 53.66), "center"),
        ("Epe", (7.07, 52.15), (4.18, 51.20), "center"),
        ("Leuna", (12.02, 51.32), (15.45, 51.46), "left"),
    ]:
        ax.annotate(label, position, xytext=text_position, ha=alignment,
                    va="center", fontsize=8.4, fontweight="bold", color="black",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.78,
                                    shrinkA=4, shrinkB=4), zorder=8)
    fig.text(0.0086, 0.95, "(a)  German–Danish power network", weight="bold", size=9.5)
    fig.legend(
        [Line([], [], c=N, marker="o", ms=3.2, lw=0.75),
         Line([], [], c=T, marker="s", ms=3.3, lw=1.4),
         Line([], [], c=O, marker="o", ms=4.0, lw=0)],
        ["Grid", "Zonal links", "Project sites"],
        loc="center", bbox_to_anchor=(0.217, 0.041), ncol=3,
        handlelength=1.2, handletextpad=0.45, columnspacing=1.2, fontsize=8.1,
    )


def network():
    f = plt.figure(figsize=(6.48, 3.62))
    a = f.add_axes([0.638, 0.157, 0.279, 0.684])
    cases = CASES
    geography(f)
    names = [
        "Mixed, 120",
        "Mixed, 240",
        "Offshore, 120",
        "Offshore, 240",
        "Losses, 120",
        "No DK links, 120",
        "Replay, 120",
        "Replay, 240",
    ]
    a.set(
        xlim=(0, 14),
        ylim=(-0.55, 7.55),
        xticks=[0, 3, 6, 9, 12],
        yticks=range(7, -1, -1),
        yticklabels=names,
        xlabel="Minimum mass shifted (t/year)",
    )
    a.grid(axis="x")
    a.tick_params(axis="y", length=0, pad=6)
    f.text(0.458, 0.95, "(b)  Exposure to the withdrawal limit", weight="bold", size=9.5)
    xmean = 0.961
    f.text(xmean, 0.878, "Mean", ha="center", va="center", weight="bold", size=8.35)
    for i, k in enumerate(cases):
        y = 7 - i
        c, mark = (T, "o") if k.endswith("120") else (O, "s")
        r = annual(load(k))
        a.hlines(y, r.min(), r.max(), lw=1.15, color=c, zorder=2)
        a.vlines([r.min(), r.max()], y - 0.10, y + 0.10, color=c, lw=0.9)
        if len(r) == 38:
            a.hlines(y, *np.quantile(r, [0.25, 0.75]), lw=5, color=c, alpha=0.44)
        else:
            a.scatter(r, np.full(len(r), y), marker="|", s=32, c=c, lw=1)
        a.plot(r.mean(), y, marker=mark, ms=5.8, mfc=c, mec="white", mew=0.7, zorder=3)
        a.text(
            (xmean - 0.638) / 0.279,
            y,
            f"{r.mean():.2f}",
            transform=a.get_yaxis_transform(),
            va="center",
            ha="center",
            weight="bold",
            color=c,
            size=8.5,
        )
    for yy in [5.5, 3.5, 1.5]:
        a.axhline(yy, xmin=-0.526, xmax=1.24, clip_on=False, color=G, lw=0.65, zorder=0)
    f.legend(
        [Line([], [], c=D, lw=1), Line([], [], c=D, lw=5, alpha=0.55)],
        ["Range", "Middle 50%"],
        loc="center",
        bbox_to_anchor=(0.678, 0.878),
        ncol=2,
        fontsize=8.1,
    )
    output(f, "network")


def technology():
    fig = plt.figure(figsize=(6.48, 2.97))
    a = fig.add_axes([0.095, 0.196, 0.366, 0.661])
    b = fig.add_axes([0.592, 0.196, 0.383, 0.661])
    t = pd.date_range("1980", "2018", freq="h", inclusive="left")
    t = t[~((t.month == 2) & (t.day == 29))]
    x = np.load(ROOT / "input/wind240_mw.npy")
    p = np.load(ROOT / "input/wind240_base.npy")
    i = np.flatnonzero(x < 30.0)
    u = max(np.split(i, np.where(np.diff(i) != 1)[0] + 1), key=len)

    gap = GAP
    assert len(u) == 30 and t[u[0]] == pd.Timestamp("1997-12-22 06:00")
    a.set_title("(a)  Production below 30 MW", loc="left")
    a.set(
        xlim=(0, 30),
        ylim=(0, 545),
        xticks=range(0, 31, 6),
        yticks=range(0, 501, 100),
        ylabel="Hydrogen output (kg/h)",
        xlabel="Hours from 22 Dec 1997, 06:00 UTC",
    )
    a.grid(axis="y")
    a.bar(np.arange(30) + 0.5, p[u] * 1000, width=0.89, color=T, edgecolor="none", zorder=2)
    a.axhline(1000 * gap, c=O, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
    a.text(1, 63, "49.66 kg/h gap", fontsize=8.1, c=O, weight="bold")
    a.annotate(
        f"{p[u].sum():.2f} t in {(p[u] > 0).sum()} h",
        xy=(19, 351),
        xytext=(1, 416),
        arrowprops=dict(
            arrowstyle="-",
            shrinkB=1,
            color=T,
            lw=0.85,
            connectionstyle="angle,angleA=0,angleB=142,rad=0",
        ),
        color=T,
        weight="bold",
        fontsize=8.4,
    )
    a.text(
        1,
        258,
        "Single 300 MW unit\nwith 10% minimum:\nno production",
        color=D,
        va="center",
        fontsize=8.25,
        linespacing=1.19,
        bbox=dict(fc="white", ec="none", pad=1.8),
    )
    title(b, "(b)  Effect of a single block")
    baseline = annual(load(variant="no_outage"))
    mins = np.arange(101) / 10  # percentage of 300 MW
    trials = np.array([annual(np.where(x < 3 * m, 0.0, x * 5.6 / 300)) for m in mins])
    diff = trials - baseline
    b.plot(mins, diff, color="#A7C0D9", lw=0.58, alpha=0.78)
    mean = b.plot(mins, diff.mean(axis=1), c=N, lw=1.9)
    b.plot(mins[[50, 100]], diff.mean(axis=1)[[50, 100]], "o", c=N, ms=5, mec="white", mew=0.65)
    b.axhline(0, color=D, lw=0.7, zorder=1)
    for i, xy in [(50, (3.7, 3.55)), (100, (7.35, 9.62))]:
        v = diff[i].mean()
        b.annotate(
            f"+{v:.2f}",
            xy=(mins[i], v),
            xytext=xy,
            size=8.2,
            ha="center",
            weight="bold",
            arrowprops=dict(arrowstyle="-", shrinkB=3, lw=0.75, color=N),
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    b.legend(
        handles=[Line([], [], c="#8FADCB", lw=1), mean[0]],
        labels=["Individual years", "Mean"],
        loc="upper left",
        borderaxespad=0.3,
    )
    b.set(
        xlabel="Minimum block load (% of rating)",
        xticks=[0, 2, 4, 6, 8, 10],
        xlim=(-0.08, 10.35),
        ylim=(-0.36, 10.74),
        yticks=np.arange(0, 11, 2),
        ylabel="Extra mass shifted (t/year)",
    )
    output(fig, "technology")


def gridcheck():
    years = 8
    q = {n: sites(n) < 0.1 - 1e-9 for n in [120, 240, 635]}
    f = plt.figure(figsize=(6.48, 3.72))
    a = f.add_axes([0.004, 0.035, 0.434, 0.84])
    b = f.add_axes([0.555, 0.603, 0.429, 0.246])
    c = f.add_axes([0.555, 0.185, 0.429, 0.196])
    f.text(0.004, 0.944, "(a)  German grid before clustering", size=9.15, weight="bold")
    f.text(0.505, 0.944, "(b)  Hours in runs below 0.1 MW", size=9.15, weight="bold")
    f.text(0.505, 0.423, "(c)  Agreement with 635 sites", size=9.15, weight="bold")
    scale = np.array([70.0, 111.0])
    for region in json.loads((DATA / "de_border.geojson").read_text())["coordinates"]:
        poly = np.array(region[0]) * scale
        a.fill(*poly.T, fc="#F5F8F9", ec="#95AAB2", lw=0.6)
    nodes = pd.read_csv(DATA / "nodes635.csv")
    xy = nodes[["x", "y"]].values * scale
    edges = pd.read_csv(DATA / "branches635.csv")
    end = xy[edges[["i", "j"]].values]
    a.add_collection(LineCollection(end, color="#5B87A2", linewidths=0.5, alpha=0.88))
    a.scatter(*xy.T, s=1.9, color="#224C69", lw=0)
    x, y = xy[550]
    a.scatter(x, y, s=39, color=O, ec="white", lw=0.7, zorder=7)
    a.annotate(
        "Lingen",
        (x, y),
        xytext=(x - 86, y + 115),
        ha="center",
        fontsize=8.3,
        weight="bold",
        color=O,
        arrowprops=dict(arrowstyle="-", color=O, lw=0.9),
    )
    for j, label in [(520, "DK1"), (461, "DK2")]:
        x, y = xy[j]
        a.scatter(x, y, s=27, marker="s", color=T, ec="white", lw=0.6, zorder=7)
        a.annotate(
            label,
            (x, y),
            xytext=(x + 22, y + 44),
            ha="center",
            fontsize=8.0,
            weight="bold",
            color=T,
            arrowprops=dict(arrowstyle="-", color=T, lw=0.85),
        )
    a.set_aspect("equal")
    a.axis("off")
    a.set(xlim=(5.65 * 70, 15.3 * 70), ylim=(47.1 * 111, 55.42 * 111))
    a.plot([6.05 * 70, 6.05 * 70 + 100], [47.8 * 111] * 2, c=N, lw=1.35)
    a.text(6.05 * 70 + 50, 47.45 * 111, "100 km", ha="center", fontsize=8)
    b.grid(axis="y")
    bins = np.arange(6)
    maxh = 0
    for j, (n, col) in enumerate([(120, T), (240, O), (635, M)]):
        ed = np.diff(np.r_[0, q[n].astype(int), 0])
        durations = np.flatnonzero(ed == -1) - np.flatnonzero(ed == 1)
        hours = np.bincount(np.minimum(durations, 6), weights=durations, minlength=7)[1:] / years
        assert np.isclose(hours.sum() * years, sum(q[n]))
        b.bar(bins + 0.248 * (j - 1), hours, 0.212, color=col, label=f"{n}")
        maxh = max(maxh, max(hours))
    b.set(
        xticks=bins,
        xticklabels=["1 h", "2 h", "3 h", "4 h", "5 h", "≥6 h"],
        xlim=(-0.58, 5.58),
        ylim=(0, 1.34 * maxh),
        ylabel="Hours per year",
    )
    b.legend(
        ncol=3,
        loc="upper center",
        columnspacing=1.4,
        fontsize=8.2,
        handlelength=1.3,
        borderaxespad=0.04,
    )
    c.grid(axis="x")
    c.tick_params(axis="y", length=0)
    c.set(ylim=(-0.6, 1.6), yticks=[0, 1], yticklabels=["240", "120"])
    c.set_xlabel("Hours below 0.1 MW, " + "2010" + "–" + "2017", labelpad=1.8)
    c.spines["left"].set_visible(False)
    for j, n in enumerate([240, 120]):
        v = np.array([sum(q[n] & q[635]), sum(~q[n] & q[635]), sum(q[n] & ~q[635])])
        for k, (count, color) in enumerate(zip(v, ["#94B4DA", "#D8E5EF", "#E7AE91"])):
            if count == 0:
                continue
            left = v[:k].sum()
            c.barh(j, count, left=left, height=0.69, color=color, ec="white", lw=0.5)
            c.text(
                left + count / 2,
                j,
                str(count),
                color=N if k == 1 else "white",
                ha="center",
                va="center",
                fontsize=7.7,
                weight="bold",
            )
    c.set_xlim(0, max(sum(q[n] | q[635]) for n in [120, 240]) * 1.035)
    f.legend(
        [Patch(color="#94B4DA"), Patch(color="#D8E5EF"), Patch(color="#E7AE91")],
        ["Both", "635 only", "Clustered only"],
        bbox_to_anchor=(0.748, 0.026),
        loc="center",
        ncol=3,
        fontsize=8.15,
        handlelength=1.0,
        columnspacing=1.12,
    )
    output(f, "gridcheck")


if __name__ == "__main__":
    network()
    technology()
    gridcheck()
