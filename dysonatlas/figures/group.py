"""(a) Temperature and fractional luminosity of the unexplained sources beside emission-line stars and known dusty stars. (b) Their tangential velocities."""
import matplotlib.patheffects as effects
import numpy as np
from matplotlib.lines import Line2D

from .style import plt, save, table, use

BLUE, AMBER, LIGHT, GREY, INK = "#1f5fa8", "#e08214", "#b5b5b5", "#9a9a9a", "#111111"
LABELS = {"J201043": (1, 7, "left"), "J181248": (6, -2, "left"), "J075411": (6, -3, "left"), "J103639": (-6, -3, "right"), "J101654": (-2, 4, "right"),
          "J051838": (-6, -1, "right"), "J174601": (-6, -3, "right")}


def cumulative(v):
    """Steps of the fraction of stars that are slower."""
    v = np.sort(v)
    return np.r_[0, np.repeat(v, 2), 200], np.r_[0, 0, np.repeat(np.arange(1, len(v) + 1) / len(v), 2)[:-1], 1]


def main():
    use(9)
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.45), gridspec_kw=dict(width_ratios=[1.5, 1]))
    figure.subplots_adjust(left=0.085, right=0.98, top=0.97, bottom=0.13, wspace=0.2)
    group = {name: g for name, g in table("group_stars").groupby("group")}
    candidates, warm = group["Dyson sphere candidate"], group["warm-excess source"]
    for name, style in (("emission-line star", dict(s=5, color=LIGHT, lw=0)), ("known dusty star", dict(s=22, marker="s", color=AMBER, lw=0.5, ec="white")),
                        ("warm-excess source", dict(s=24, marker="D", fc="white", ec=BLUE, lw=1.1, zorder=4)), ("Dyson sphere candidate", dict(s=28, marker="D", color=BLUE, ec="white", lw=0.5, zorder=5))):
        left.scatter(group[name].temperature_K, group[name].infrared_fraction, **style)
    for r in candidates[candidates.star.isin(LABELS)].itertuples():
        x, y, side = LABELS[r.star]
        left.annotate(r.star, (r.temperature_K, r.infrared_fraction), xytext=(x, y), textcoords="offset points", ha=side, fontsize=7.6, zorder=6, path_effects=[effects.withStroke(linewidth=2, foreground="white")])
    left.set(xscale="log", yscale="log", xlim=(90, 1500), ylim=(0.0021, 0.9), xlabel="Blackbody temperature of the excess (K)", ylabel=r"$f=L_{\rm IR}/L_\star$")
    left.minorticks_off()
    left.set_xticks([100, 200, 300, 500, 1000], ["100", "200", "300", "500", "1000"])
    left.set_yticks([0.01, 0.03, 0.1, 0.3], ["0.01", "0.03", "0.1", "0.3"])
    handles = [Line2D([], [], ls="", **k) for k in (dict(marker="D", mfc=BLUE, mec=BLUE, ms=5, label="Dyson sphere candidate"), dict(marker="D", mfc="white", mec=BLUE, ms=5, label="warm-excess source"),
                                                    dict(marker="o", color=LIGHT, ms=3, label="emission-line star"), dict(marker="s", color=AMBER, ms=5, label="known dusty star"))]
    left.legend(handles=handles, loc="lower right", ncol=2, columnspacing=1.2, fontsize=7.6, frameon=False, handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3)
    left.text(0.02, 0.97, "(a)", transform=left.transAxes, va="top")

    field, dashes, dots = table("group_field"), (0, (4, 2)), (0, (1, 1))
    right.plot(*cumulative(table("group_velocities").velocity_km_s), color=GREY, lw=1.6)
    right.plot(field.velocity_km_s, field.fraction_slower, color=INK, lw=1, ls=dashes)
    right.plot(*cumulative(candidates.velocity_km_s), color=BLUE, lw=1.8)
    right.plot(*cumulative(warm.velocity_km_s), color=BLUE, lw=1.1, ls=dots)
    for y, text, colour, line, width in ((0.46, "emission-line stars", GREY, "-", 1.6), (0.37, f"candidates ({len(candidates)})", BLUE, "-", 1.8), (0.28, f"warm excess ({len(warm)})", BLUE, dots, 1.1), (0.19, "matched field stars", INK, dashes, 1)):
        right.plot([45, 53], [y + 0.015, y + 0.015], color=colour, ls=line, lw=width)
        right.text(55, y, text, fontsize=8.5)
    right.set(xlim=(0, 100), ylim=(0, 1.02), xlabel=r"Peculiar tangential velocity (km s$^{-1}$)", ylabel="Cumulative fraction")
    right.text(0.97, 0.04, "(b)", transform=right.transAxes, ha="right")
    save(figure, "group")


if __name__ == "__main__":
    main()
