"""Physical hydrogen supply system and the refinery response connection."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from plot_style import prepare_figure

HYDROGEN = "#157C80"
ELECTRICITY = "#AD780F"
CONTROL = "#555555"
EDGE = "#6A777D"


def draw_system(destination):
    """Draw accounting connections; these do not specify a pipe layout."""
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 10.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(7.8, 4.75))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set_xlim(0, 10.1)
    ax.set_ylim(-0.42, 5.9)
    ax.axis("off")

    def text(x, y, value, size=10, weight="normal", **kw):
        return ax.text(x, y, value, ha="center", va="center", fontsize=size,
                       fontweight=weight, color="black", zorder=5, **kw)

    def box(x, y, w, h, label, color="#FFFFFF", size=10, weight="normal"):
        patch = FancyBboxPatch((x-w/2, y-h/2), w, h,
            boxstyle="round,pad=0.015,rounding_size=0.07", linewidth=0.9,
            facecolor=color, edgecolor=EDGE, zorder=3)
        ax.add_patch(patch)
        text(x, y, label, size, weight)
        return patch

    def line(points, color=HYDROGEN, style="-", width=1.7):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, lw=width, ls=style, zorder=2,
                solid_joinstyle="round", solid_capstyle="round")

    def arrow(start, end, color=HYDROGEN, style="-", both=False, width=1.7):
        ax.add_patch(FancyArrowPatch(start, end,
            arrowstyle="<->" if both else "-|>", mutation_scale=12,
            linewidth=width, color=color, linestyle=style,
            shrinkA=0, shrinkB=0, zorder=2))

    # Light domain backgrounds keep the physical sides distinct without a
    # geographical or pipeline interpretation.
    ax.add_patch(FancyBboxPatch((0.15, 0.05), 5.91, 5.55,
        boxstyle="round,pad=0.03,rounding_size=0.1", facecolor="#F4F8F8",
        edgecolor="#D1DFDF", linewidth=0.8, zorder=0))
    ax.add_patch(FancyBboxPatch((6.28, 0.05), 3.65, 5.55,
        boxstyle="round,pad=0.03,rounding_size=0.1", facecolor="#F8F8F6",
        edgecolor="#DDDDD5", linewidth=0.8, zorder=0))
    text(3.08, 5.7, "Hydrogen supplier", 11.5, "bold")
    text(8.1, 5.7, "Refinery", 11.5, "bold")

    # Electricity and upstream hydrogen sources.
    box(1.35, 4.96, 2.05, 0.66, "Renewable electricity\nwith grid limits", "#FCF3DC", 9.4)
    box(1.35, 3.84, 2.05, 0.63, "Electrolyser", "#E1F0EF", 10.5)
    arrow((1.35, 4.61), (1.35, 4.18), ELECTRICITY, width=2.1)
    box(1.35, 2.65, 2.05, 0.68, "Regular backup\nadvance purchases", "#FFFFFF", 10)
    box(1.35, 1.42, 2.05, 0.78, "Emergency purchases\nhourly and daily limits", "#FFFFFF", 9.7)
    box(4.43, 2.65, 1.62, 0.85, "Hydrogen\nsupply balance", "#E1F0EF", 10)
    line([(2.39,3.84),(2.83,3.84),(2.83,1.42),(2.39,1.42)])
    line([(2.39,2.65),(2.83,2.65)])
    arrow((2.83,2.65),(3.60,2.65))
    ax.add_patch(Circle((2.83,2.65),0.033,facecolor=HYDROGEN,edgecolor="none",zorder=4))

    # The cavern is separately nominated; it is not in series with either
    # local store.
    box(4.43, 4.96, 2.15, 0.66, "Cavern storage", "#E6EDF6", 10.5)
    arrow((4.43, 4.61), (4.43,3.10), both=True)
    text(5.03, 3.91, "Injection /\nwithdrawal", 9.2)

    # Local buffer and reserve are separate volumes with a shared port.
    # Both branches meet the shared connection, not each other in series.
    box(3.70, 0.58, 1.55, 0.75, "Ordinary buffer\nroutine balancing", "#E2EFE6", 9.3)
    box(5.28, 0.58, 1.48, 0.75, "Reserve\nshortfall cover", "#F5E9D9", 9.3)
    line([(3.70,0.98),(3.70,1.25),(5.28,1.25),(5.28,0.98)])
    arrow((4.43,1.25),(4.43,2.21),both=True)
    text(5.20,1.76,"Shared\n5.6 t/h limit",9.2)
    ax.add_patch(Circle((4.43,1.25),0.033,facecolor=HYDROGEN,edgecolor="none",zorder=4))

    # Surplus is an alternative outlet and can be used for reserve refill.
    line([(3.78,3.10),(3.78,3.67)])
    arrow((3.78,3.67),(3.20,3.67))
    text(3.29,4.04,"Surplus\nsale",9.1)

    # The refinery header combines contracted deliveries and an operating
    # reformer while process demand stays fixed.
    box(7.50,2.65,1.90,0.85,"Hydrogen header","#EDEDE7",10.5)
    arrow((5.26,2.65),(6.53,2.65))
    text(5.90,3.10,"Refinery\ndelivery",9.5)
    box(7.50,4.96,2.05,0.66,"Constant process\ndemand","#EDEDE7",10)
    arrow((7.50,3.10),(7.50,4.61))
    box(7.50,0.75,2.05,0.90,"Onsite reformer\nbaseline production\n+ temporary response","#F4E5DC",9.3)
    arrow((7.50,1.22),(7.50,2.21))
    text(6.79,1.72,"Onsite\nhydrogen",9.2)
    box(9.12,1.85,1.28,0.72,"Supplier\ncommand","#FFFFFF",9.3)
    line([(9.12,1.47),(9.12,0.75),(8.56,0.75)],CONTROL,"--",1.3)
    arrow((8.72,0.75),(8.54,0.75),CONTROL,"--",width=1.3)
    text(9.12,0.36,"Delayed\noutput change",8.9)

    # Legend: all labels are black; line appearance identifies the flow type.
    arrow((0.68,-0.22),(1.22,-0.22),ELECTRICITY,width=2.1)
    text(1.77,-0.22,"Electricity",9.3)
    arrow((3.00,-0.22),(3.54,-0.22),HYDROGEN)
    text(4.10,-0.22,"Hydrogen",9.3)
    arrow((5.40,-0.22),(5.94,-0.22),CONTROL,"--",width=1.3)
    text(6.87,-0.22,"Response command",9.3)
    prepare_figure(fig)
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination/"system.pdf",metadata={"Title":"Hydrogen supply system"})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"figures")
    args=parser.parse_args()
    draw_system(args.output)
