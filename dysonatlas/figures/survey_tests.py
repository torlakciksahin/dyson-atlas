"""Three tests of the association of the infrared excesses with their stars: offsets, proper motions, and the rate of dusty stars against velocity.

Blue marks excesses at the position of the star, grey those of unrelated sources.
The plotted values were counted in the full survey, which is not part of this repository.
"""
import numpy as np

from .style import DASHED, INK, plt, save, table, use

BLUE, GREY, LIGHT = "#1f5fa8", "#808080", "#d6d6d6"


def offsets(axis, t):
    """Surface density of the excess sources; the level is that between 1 and 2 arcsec."""
    area = np.pi * (t.offset_to**2 - t.offset_from**2)
    density, edges = t.stars / area, [*t.offset_from, t.offset_to.iloc[-1]]
    far = t.offset_from.between(0.99, 1.81)
    level = t.stars[far].sum() / area[far].sum()
    near = t.offset_to < 1.01
    axis.stairs(density, edges, color=LIGHT, fill=True)
    axis.stairs(density[near], [*t.offset_from[near], 1], baseline=level, color=BLUE, fill=True)
    axis.axhline(level, color=GREY, lw=1.1, ls=DASHED)
    axis.text(0.32, 2.35e4, "excesses at the star:\n" + f"{density[0] / level:.0f} times the background", va="center", color=BLUE, linespacing=1.25)
    axis.text(1.65, 480, "unrelated background sources", ha="center", va="center")
    axis.set(yscale="log", xlim=(0, 3), ylim=(250, 8e4), xlabel="Offset from the star (arcsec)", ylabel="Excesses per square arcsec")
    axis.set_yticks([1e3, 1e4], ["1000", "10,000"])
    axis.set_title("Many excesses are centred\non the star")


def motions(axis, t):
    """Motion of the WISE source along that of the star. A stationary source with a share s of the light leaves 1 - s."""
    axis.axhline(1, color=BLUE, lw=1.1, ls=DASHED)
    axis.plot([0, 1], [1, 0], color=GREY, lw=1.1, ls=DASHED)
    for group, colour, marker in (("offset excesses", GREY, "o"), ("centred excesses", BLUE, "s")):
        q = t[(t.group == group) & (t.stars >= 30)]
        axis.errorbar(q.flux_share, q.motion_ratio, q.error, fmt=marker, ms=5, color=colour, lw=1)
    axis.text(0.97, 1.2, "excesses at the star", ha="right", va="center", color=BLUE)
    axis.text(0.04, 0.2, "offset excesses\nstay behind", va="center", linespacing=1.2)
    axis.text(0.29, 0.62, "source at rest", rotation=-45, transform_rotates_text=True, rotation_mode="anchor", ha="center", va="top")
    axis.set(xlim=(0, 1), ylim=(0, 1.4), xlabel="Excess share of the W1 and W2 light", ylabel="Infrared motion / stellar motion")
    axis.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    axis.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axis.set_title("Excesses at the star\nmove with it")


def rates(axis, t):
    """Points where the rate is well measured, otherwise 95 per cent upper limits. The last bin is open."""
    for r in t.itertuples():
        high = min(r.velocity_to, 200)
        x, half = (r.velocity_from + high) / 2, (high - r.velocity_from) / 2
        if r.per_million > 0 and r.per_million_16 / r.per_million < 0.8 or r.per_million > 30:
            axis.errorbar(x, r.per_million, [[r.per_million - r.per_million_16], [r.per_million_84 - r.per_million]], xerr=half, fmt="s", ms=5, color=BLUE, lw=1)
        else:
            axis.errorbar(x, r.per_million_95, yerr=0.5 * r.per_million_95, xerr=half, uplims=True, color=GREY, lw=1, capsize=2)
    axis.text(24, 60, "60 per million", va="center", color=BLUE)
    axis.text(148, 27, "upper\nlimits", ha="right", va="center", linespacing=1.1)
    axis.annotate("", (0.49, 0.93), (0.27, 0.93), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    axis.text(0.03, 0.93, "younger", transform=axis.transAxes, va="center")
    axis.text(0.97, 0.93, "older on average", transform=axis.transAxes, ha="right", va="center")
    axis.set(xlim=(0, 200), ylim=(0, 90), xlabel=r"Tangential velocity (km s$^{-1}$)", ylabel="Stars with bright excess per million")
    axis.set_yticks([0, 20, 40, 60, 80])
    axis.set_title("Bright warm excesses are rare\naround fast, older stars")


def main():
    use(8.5, axes_titlesize=9.5, axes_titlelocation="left", axes_titlepad=5, axes_labelsize=9)
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))
    figure.subplots_adjust(left=0.083, right=0.98, bottom=0.155, top=0.85, wspace=0.34)
    offsets(axes[0], table("survey_offsets"))
    motions(axes[1], table("survey_motion"))
    rates(axes[2], table("survey_rates"))
    save(figure, "survey_tests")


if __name__ == "__main__":
    main()
