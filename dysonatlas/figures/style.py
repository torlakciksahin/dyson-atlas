"""Fonts, colours and saving, common to all figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..config import data, results

INK, GREY, BLUE, ORANGE, RED, AMBER = "#111111", "#8a8a8a", "#2166ac", "#d95f02", "#b2182b", "#e08214"
DASHED = (0, (4, 2))


def use(size=9, **more):
    """Settings for one figure; settings of figures drawn before do not remain."""
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": size, "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42} | {k.replace("_", "."): v for k, v in more.items()})


def table(name):
    """Plotted values from data/figures."""
    return pd.read_csv(data(f"figures/{name}.csv"))


def save(figure, name, dpi=200, pdf_dpi=300):
    figure.savefig(results(f"figures/{name}.pdf"), dpi=pdf_dpi)
    figure.savefig(results(f"figures/{name}.png"), dpi=dpi)
    plt.close(figure)
