"""Semi-amplitude of J060604 against wavelength, compared with grains that scatter and emit and with grey reflection."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from .style import BLUE, INK, ORANGE, plt, save, table, use


def main():
    use(8.5)
    points, model = table("greylight_points"), table("greylight_models")
    wave = np.linspace(0.5, 3, 300)
    heat, debris = PchipInterpolator(model.wavelength_um, model.heat)(wave), table("greylight_held_debris")
    figure, axis = plt.subplots(figsize=(3.35, 2.5), layout="constrained")
    axis.plot(debris.wavelength_um, debris.semi_amplitude_percent, color=ORANGE, lw=1.1, ls="--", marker="s", mfc="white", ms=4, label="carbon grains held by a planet", zorder=3)
    axis.plot(wave, 0.81 + heat, color=INK, lw=1.1, label="grey reflection and heat")
    axis.plot(wave, heat, color="#1b9e77", lw=1.1, ls=":", label="heat alone")
    for source, label, style in (("J060604, SPHEREx", "J060604, SPHEREx", dict(fmt="s", color=BLUE, ms=3.6, lw=0.9, zorder=4)), ("J060604, Gaia G", r"J060604, $\it{Gaia}$ $G$", dict(fmt="D", color=BLUE, ms=3.6, lw=0.9, zorder=4)),
                                 ("comparison stars, mean", "comparison stars, mean", dict(fmt="o", color="#a5a5a5", ms=3, lw=0.8))):
        q = points[points.source == source]
        axis.errorbar(q.wavelength_um, q.semi_amplitude_percent, q.error_percent, xerr=q.half_width_um if q.half_width_um.notna().all() else None, label=label, **style)
    axis.set(xlim=(0.45, 2.55), ylim=(-0.4, 5.4), xlabel=r"Wavelength ($\mu$m)", ylabel="Semi-amplitude (per cent of star)")
    axis.legend(frameon=False, fontsize=7.5, loc="upper left", labelspacing=0.3)
    save(figure, "greylight")


if __name__ == "__main__":
    main()
