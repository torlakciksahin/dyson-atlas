"""SEDs and images of five candidates that were studied in more detail. Curves, points and images are in data/figures."""
import numpy as np
from matplotlib.ticker import FuncFormatter

from ..config import data
from .style import BLUE, ORANGE, RED, plt, save, table, use

INK, GREY = "#191919", "#666666"
# name, text beside the name, range of the flux axis (mJy)
STARS = {"J101654": ("J101654", "190 K, $f$ = 0.053", (0.1628, 384.921)), "J103639": ("J103639", "134 K, $f$ = 0.048", (0.05225, 103.1265)),
         "J174601": ("J174601", "192 K, $f$ = 0.012", (0.17985, 201.9165)), "J075411": ("J075411", "247 K, $f$ = 0.052", (0.0176, 31.203)),
         "J050442": ("J050442", "233 K, $f$ = 0.041", (0.14465, 122.1074))}
IMAGES = (("r", "Optical ($r$)"), ("w3", "W3"), ("w4", "W4"), ("w3_wide", "W3, wide field"))


def sed(axis, curve, points):
    axis.plot(curve.wavelength_um, curve.photosphere_mjy, color=GREY, lw=1.1, label="photosphere")
    axis.plot(curve.wavelength_um, curve.blackbody_mjy, color=RED, lw=1.3, ls=(0, (4, 2)), label="blackbody")
    axis.plot(curve.wavelength_um, curve.photosphere_mjy + curve.blackbody_mjy, color=INK, lw=0.8, label="total")
    q = points[points.source == "SPHEREx"]
    axis.plot(q.wavelength_um, q.flux_mjy, "o", ms=2.3, mfc="white", mec=BLUE, mew=0.6, zorder=3, label="SPHEREx")
    q = points[points.source == "Gaia and 2MASS"]
    axis.plot(q.wavelength_um, q.flux_mjy, "^", ms=4.2, color=GREY, mec="white", mew=0.4, zorder=4, label="Gaia and 2MASS")
    q = points[points.source == "WISE"]
    axis.errorbar(q.wavelength_um, q.flux_mjy, q.error_mjy, fmt="s", ms=4, color=ORANGE, mec="white", mew=0.4, elinewidth=0.9, zorder=5, label="WISE")


def image(axis, picture, star, name):
    """The images are stored on their display scale: optical arcsinh, WISE relative to the peak of the source."""
    low, high = dict(r=(-0.3, np.arcsinh(120)), w3=(-0.12, 1), w4=(-0.12, 1), w3_wide=(-0.015, 0.05) if star == "J101654" else (-0.05, 0.25))[name]
    axis.imshow(picture.astype(float), origin="lower", cmap="gray_r", vmin=low, vmax=high)
    n = len(picture)
    centre = n / 2 - 0.5
    for x, y in ((1, 0), (0, 1)):
        axis.plot([centre + x * n * 0.11, centre + x * n * 0.20], [centre + y * n * 0.11, centre + y * n * 0.20], color=RED, lw=1.1)
    axis.set(xticks=[], yticks=[])
    for side in axis.spines.values():
        side.set_linewidth(0.5)


def main():
    use(9, xtick_major_width=0.6, ytick_major_width=0.6, text_color=INK, axes_labelcolor=INK, xtick_color="#444444", ytick_color="#444444")
    curves, points, pictures = table("five_curves"), table("five_photometry"), np.load(data("figures/five_images.npz"))
    figure = plt.figure(figsize=(7.1, 7.0))
    grid = figure.add_gridspec(5, 5, width_ratios=[2.35, 1, 1, 1, 1], left=0.068, right=0.995, top=0.94, bottom=0.06, wspace=0.04, hspace=0.07)
    for row, (star, (name, text, limits)) in enumerate(STARS.items()):
        axis = figure.add_subplot(grid[row, 0])
        sed(axis, curves[curves.star == star], points[points.star == star])
        axis.set(xscale="log", yscale="log", xlim=(0.45, 30), ylim=limits)
        axis.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"] if row == 4 else [])
        axis.minorticks_off()
        axis.tick_params(length=2.5, pad=2, top=True, right=True)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.text(0.03, 0.95, name, transform=axis.transAxes, va="top", fontsize=9.5)
        axis.text(0.97, 0.95, text, transform=axis.transAxes, va="top", ha="right", fontsize=8)
        if row == 0:
            handles = axis.get_legend_handles_labels()
        if row == 2:
            axis.set_ylabel("Flux density (mJy)", labelpad=2)
        if row == 4:
            axis.set_xlabel(r"Wavelength ($\mu$m)", labelpad=2)
        for column, (key, title) in enumerate(IMAGES):
            axis = figure.add_subplot(grid[row, column + 1])
            image(axis, pictures[f"{star}_{key}"], star, key)
            if row == 0:
                axis.set_title(title, fontsize=9, pad=3)
            if row == 4:  # scale bars: 10 arcsec of 60, and 1 arcmin of 8
                n, length, label = (240, 40, "10 arcsec") if column < 3 else (300, 37.5, "1 arcmin")
                axis.plot([n * 0.06, n * 0.06 + length], [n * 0.07] * 2, color=INK, lw=1.4)
                axis.text(n * 0.06, n * 0.10, label, fontsize=8, va="bottom")
    figure.legend(*handles, loc="upper left", bbox_to_anchor=(0.062, 0.999), ncol=6, fontsize=8.5, frameon=False, handlelength=1.9, columnspacing=1.3, borderaxespad=0.1)
    save(figure, "five")


if __name__ == "__main__":
    main()
