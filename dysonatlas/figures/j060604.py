"""J060604: (a) SED in 2010 March, (b, c) bodies on the fitted eccentric orbits at maximum and minimum, (d) semi-amplitude at short wavelengths.

Panels a and d are drawn from plotted values. The bodies of b and c are placed here: the mean eccentricity, its spread and the width of
the bunch are rounded values of the fit in dysonatlas.j060604. Their arrangement in space is not measured; the orbits are drawn aligned.
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.interpolate import PchipInterpolator

from ..j060604.swarm import ORBIT, SPHERE_TEMPERATURE, eccentric_anomaly
from .style import BLUE, INK, ORANGE, plt, save, table, use

GREEN, GREY = "#1b9e77", "#777777"
ECCENTRICITY, SPREAD, WIDTH, BODIES = 0.60, 0.18, 1.60, 1600


def sed(axis):
    curves, points = table("j060604_sed_curves"), table("j060604_sed_points")
    w, steady = curves.wavelength_um, curves.star + curves.cool
    axis.fill_between(w, steady + curves.warm_minimum, steady + curves.warm_maximum, color=ORANGE, alpha=0.18, lw=0)
    axis.plot(w, curves.star, color=GREY, lw=0.9, ls="--")
    axis.plot(w, curves.warm, color=ORANGE, lw=0.9, ls="-.")
    axis.plot(w, curves.cool, color=GREEN, lw=0.9, ls=":")
    axis.plot(w, steady + curves.warm, color=INK, lw=1)
    for source, label, style in (("SkyMapper, Gaia, 2MASS", None, dict(fmt="o", ms=3.8, color=INK, lw=0.8)), ("SPHEREx", "SPHEREx, 2026 March (near maximum)", dict(fmt="o", ms=3.6, color=BLUE, mfc="white", mew=0.8, lw=0.7)),
                                 ("WISE", "WISE, 2010 March", dict(fmt="s", ms=4.2, color=ORANGE, lw=0.8, zorder=5))):
        q = points[points.source == source]
        axis.errorbar(q.wavelength_um, q.flux, q.error, label=label or source, **style)
    axis.set(xscale="log", yscale="log", xlim=(0.3, 35), ylim=(8e-16, 3e-11), xlabel="Wavelength (µm)", ylabel=r"$\lambda F_\lambda$ (erg s$^{-1}$ cm$^{-2}$)")
    axis.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    axis.minorticks_off()
    axis.legend(frameon=False, fontsize=7.6, loc="upper right")
    for x, y, text, colour, side in ((1.45, 1.0e-12, "star, 5850 K", GREY, "right"), (1.72, 2.3e-15, "warm, 552 K", ORANGE, "right"), (5.6, 2.3e-15, "cool, 296 K", GREEN, "left"), (12.5, 2.3e-12, "671-d cycle", ORANGE, "center")):
        axis.text(x, y, text, color=colour, fontsize=8.2, ha=side)
    axis.text(0.015, 0.94, "(a)", transform=axis.transAxes)


def bodies(figure):
    rng = np.random.default_rng(4)
    e = np.clip(rng.normal(ECCENTRICITY, SPREAD, BODIES), 0.02, 0.93)
    behind = rng.normal(0, WIDTH, BODIES)
    colours, scale = LinearSegmentedColormap.from_list("heat", ["#8fa9c4", "#c9b79a", "#e8943a", "#c8330c"]), Normalize(200, 600)
    circle = np.linspace(0, 2 * np.pi, 300)
    for k, (anomaly, title) in enumerate(((0, "(b) maximum"), (np.pi, "(c) minimum"))):
        axis = figure.add_axes([0.514 + 0.208 * k, 0.575, 0.211, 0.385])
        x = eccentric_anomaly(e, (anomaly + behind + np.pi) % (2 * np.pi) - np.pi)
        temperature = SPHERE_TEMPERATURE / np.sqrt(1 - e * np.cos(x))
        order = np.argsort(temperature)
        dots = axis.scatter((ORBIT * (np.cos(x) - e))[order], (ORBIT * np.sqrt(1 - e**2) * np.sin(x))[order], c=temperature[order], cmap=colours, norm=scale, s=1.7, lw=0, rasterized=True)
        axis.plot(ORBIT * (np.cos(circle) - ECCENTRICITY), ORBIT * np.sqrt(1 - ECCENTRICITY**2) * np.sin(circle), color="#222222", lw=0.6)
        axis.plot(np.cos(circle), np.sin(circle), color="#555555", lw=0.7, ls=":")
        axis.plot(0, 0, "o", ms=5.5, color="#f7c52b", mec="#8a6a00", mew=0.5, zorder=5)
        axis.set_aspect("equal")
        axis.set(xlim=(-3.0, 1.35), ylim=(-1.62, 1.62))
        axis.axis("off")
        axis.text(0, 1.0, title, transform=axis.transAxes)
    bar = figure.colorbar(dots, cax=figure.add_axes([0.928, 0.635, 0.010, 0.27]), extend="both")
    bar.set_label("$T$ (K)", fontsize=8, labelpad=3)
    bar.ax.tick_params(labelsize=7, length=2, pad=1.5)
    bar.set_ticks([200, 400, 600])
    bar.outline.set_linewidth(0.5)


def short_wavelengths(axis):
    points, model = table("greylight_points"), table("greylight_models")
    wave = np.linspace(0.5, 2.55, 300)
    heat, debris = PchipInterpolator(model.wavelength_um, model.heat)(wave), table("greylight_held_debris")
    axis.plot(debris.wavelength_um, debris.semi_amplitude_percent, color=ORANGE, lw=1.1, ls="--", marker="s", mfc="white", ms=4, label="carbon grains held by a planet", zorder=3)
    axis.plot(wave, 0.81 + heat, color=INK, lw=1.1, label="grey reflection and heat")
    axis.plot(wave, heat, color=GREEN, lw=1.1, ls=":", label="heat alone")
    for source, label, style in (("J060604, SPHEREx", "SPHEREx", dict(fmt="s", color=BLUE, ms=3.6, lw=0.9, zorder=4)), ("J060604, Gaia G", r"$\it{Gaia}$ $G$", dict(fmt="D", color=BLUE, ms=3.6, lw=0.9, zorder=4)),
                                 ("comparison stars, mean", "comparison stars", dict(fmt="o", color="#a5a5a5", ms=3, lw=0.8))):
        q = points[points.source == source]
        axis.errorbar(q.wavelength_um, q.semi_amplitude_percent, q.error_percent, xerr=q.half_width_um if q.half_width_um.notna().all() else None, label=label, **style)
    axis.set(xlim=(0.45, 2.5), ylim=(-0.25, 3.3), xlabel="Wavelength (µm)", ylabel="Semi-amplitude (%)")
    axis.legend(frameon=False, fontsize=7.4, loc="upper left", bbox_to_anchor=(0, 1.0), labelspacing=0.28, ncol=2, columnspacing=1.0, handlelength=1.7)
    axis.text(-0.13, 1.0, "(d)", transform=axis.transAxes)


def main():
    use(8.5, axes_edgecolor=INK, xtick_color=INK, ytick_color=INK, xtick_major_size=2.5, ytick_major_size=2.5)
    figure = plt.figure(figsize=(7.1, 3.9))
    sed(figure.add_axes([0.082, 0.098, 0.418, 0.882]))
    bodies(figure)
    short_wavelengths(figure.add_axes([0.575, 0.098, 0.41, 0.425]))
    save(figure, "j060604")


if __name__ == "__main__":
    main()
