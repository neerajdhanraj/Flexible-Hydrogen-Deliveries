"""Emergency supply screening across two networks and three buffer sizes."""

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


z = get("decision")
rates = [5, 7.5, 10, 15, 20]
W = 6.48


def decision():
    fig, axs = plt.subplots(2, 3, figsize=(W, 5.66))
    fig.subplots_adjust(left=0.113, right=0.994, top=0.934, bottom=0.159, hspace=0.29, wspace=0.1)
    caps = sorted(z.cap.unique())
    styles = {
        "empty": ("#E8EDF1", M, "No eligible plan"),
        "breach": ("#FAD5A9", "#874213", "Later breach"),
        "fixed": ("#C2D6E8", N, "Fixed delivery"),
        "gain": ("#AED8CD", "black", "Saving"),
        "loss": ("#E8B9B3", "black", "Loss"),
    }
    for i, n in enumerate([120, 240]):
        for j, H in enumerate([2, 3, 4]):
            ax = axs[i, j]
            sub = z[(z.net == n) & (z.H == H)]
            for q in sub.itertuples():
                x = rates.index(q.w)
                y = caps.index(q.cap)
                c, tc, _ = styles[q.status]
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=c, ec="white", lw=0.63))
                label = (
                    "–"
                    if q.status == "empty"
                    else (
                        "×" if q.status == "breach" else ("49.7" if 49 < q.S < 50 else f"{q.S:g}")
                    )
                )
                ax.text(
                    x,
                    y,
                    label,
                    fontsize=7.65 if len(label) > 3 else (10.5 if q.status == "breach" else 8.2),
                    ha="center",
                    va="center",
                    weight="bold",
                    color=tc,
                )
                if q.status == "loss":
                    ax.add_patch(
                        Polygon(
                            [(x + 0.49, y + 0.49), (x + 0.49, y + 0.05), (x + 0.23, y + 0.49)],
                            fc="white",
                            ec="none",
                        )
                    )
            ax.set(
                xlim=(-0.5, 4.5),
                ylim=(-0.5, len(caps) - 0.5),
                xticks=range(5),
                yticks=range(len(caps)),
            )
            ax.set_xticklabels([f"{x:g}" for x in rates])
            ax.set_yticklabels([f"{x:g}" for x in caps] if not j else [])
            ax.tick_params(length=0, pad=3)
            ax.set_title(
                f"({chr(97 + 3 * i + j)})  {n} nodes, {H} h", loc="left", fontsize=8.65, pad=5
            )
            for s in ax.spines.values():
                s.set_visible(False)
    fig.text(
        0.013,
        0.546,
        "Maximum emergency supply (t/h)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=9,
    )
    fig.text(0.553, 0.087, "Emergency gas price (EUR/kg)", ha="center", va="center", fontsize=9)
    fig.legend(
        handles=[Patch(facecolor=v[0], label=v[2]) for v in styles.values()],
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.518, 0.002),
        columnspacing=1.25,
        handlelength=1.25,
        handletextpad=0.48,
        fontsize=8.25,
    )
    save(fig, "decision")


decision()
