"""Five-history out-of-period production errors by issue-to-target lead."""

from pathlib import Path
import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_style import prepare_figure, pale_colormap
from matplotlib.patches import Patch

N, T, O, B, G, L = "#162F45", "#007C78", "#B64A21", "#35639D", "#557286", "#E2ECEF"
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "lines.solid_capstyle": "round",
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
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "legend.handlelength": 1.95,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.7,
        "lines.markersize": 4.25,
        "lines.linewidth": 1.55,
        "grid.color": "#D8E2E8",
        "grid.linewidth": 0.54,
        "axes.unicode_minus": True,
    }
)
p = Path(__file__).resolve().parent
m = pd.read_csv(p / "forecast/metrics.csv").query("first==2002 and last==2016")
assert set(m.net) == {120, 240}
q = m.groupby(["net", "model", "lead"])
assert q.size().eq(5).all() and q.seed.nunique().eq(5).all()
v = q.mae.mean()
f, aa = plt.subplots(
    1,
    2,
    figsize=(6.48, 2.89),
    gridspec_kw={"left": 0.101, "right": 0.985, "top": 0.848, "bottom": 0.263, "wspace": 0.20},
)
styles = [
    ("persist", "Persistence", B, (0, (3, 2)), "s"),
    ("prior", "Benchmark", O, "-", "^"),
    ("status", "Revised", T, "-", "o"),
]
for ax, n, tag in zip(aa, (120, 240), ("a", "b")):
    ax.set_title(f"({tag})  {n} nodes", loc="left")
    ax.set(xlim=(-0.13, 4.13), ylim=(0, 0.71), xticks=np.arange(5), yticks=np.arange(0, 0.71, 0.1))
    ax.axvspan(1.84, 2.16, color="#E7EFF3", lw=0, zorder=0)
    ax.grid(axis="y")
    for model, label, c, style, sym in styles:
        y = v.loc[n, model].to_numpy()
        assert len(y) == 5 and np.isfinite(y).all()
        ax.plot(
            np.arange(5),
            y,
            label=label,
            color=c,
            ls=style,
            marker=sym,
            ms=(4.8 if sym == "^" else 4.25),
            mec=c,
            mfc=c if sym == "o" else "white",
            mew=0.94,
        )
    lead = v.loc[n, "status", 2]
    ax.annotate(
        f"{lead:.3f}",
        (2, lead),
        xytext=(6, -10.5),
        textcoords="offset points",
        ha="left",
        va="center",
        size=8.4,
        color=T,
        weight="bold",
        bbox=dict(fc="white", pad=0.35, ec="none"),
    )
aa[0].set_ylabel("Mean absolute error (t/h)")
f.text(
    0.545, 0.129, "Target hour relative to forecast issue (h)", ha="center", va="center", size=8.8
)
legend = aa[0].get_legend_handles_labels()[0] + [
    Patch(color="#E7EFF3", label="Cavern nomination lead")
]
f.legend(
    handles=legend, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.004), borderaxespad=0.18
)
prepare_figure(f)
f.savefig(
    p / "skillplot.pdf",
    metadata={"Title": "Hydrogen production forecast errors by lead, 2002–2016"},
)
