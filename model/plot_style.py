"""Shared text and colour styling for the article figures."""

import matplotlib
from matplotlib.colors import ListedColormap
from matplotlib.text import Text
import numpy as np


def prepare_figure(figure):
    """Use black text consistently, including labels and annotations."""
    for text in figure.findobj(match=Text):
        text.set_color("black")
    for axis in figure.axes:
        axis.tick_params(axis="both", which="both", labelcolor="black")
        axis.xaxis.offsetText.set_color("black")
        axis.yaxis.offsetText.set_color("black")


def pale_colormap(name, strength=0.48):
    """Retain the colour scale while keeping black cell labels legible."""
    colours = matplotlib.colormaps[name](np.linspace(0, 1, 256))
    colours[:, :3] = 1 - strength * (1 - colours[:, :3])
    return ListedColormap(colours, name=f"{name}_pale")
