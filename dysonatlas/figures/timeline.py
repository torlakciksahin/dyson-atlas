"""Light curves of the three stars with periodic infrared excesses. The plotted means are in data/figures/timeline.csv.

The W2 excess is the flux minus that of the photosphere. SPHEREx fluxes at 4.4 to 5.0 micron were converted to W2 and averaged over a few days. For
J212512 only the published fluxes at 4.45 to 4.75 micron are used, averaged over each of the four visits.
"""
import numpy as np

from .style import BLUE, DASHED, INK, ORANGE, plt, save, table, use

GREY = "#8c8c8c"
PHOTOSPHERE = dict(J212512=0.3166, J090214=0.321)  # mJy in W2
year = lambda t: 2000 + (t - 51544.5) / 365.25
day = lambda y: (y - 2000) * 365.25 + 51544.5


def waves(t, period, origin=0.0):
    x = 2 * np.pi * (np.atleast_1d(t) - origin) / period
    return np.c_[np.ones(len(x)), np.cos(x), np.sin(x)]


def fit(t, y, e, period, origin=0.0):
    """Coefficients and chi-squared of a sinusoid with a free level."""
    a = waves(t, period, origin) / e[:, None]
    c = np.linalg.lstsq(a, y / e, rcond=None)[0]
    return c, ((y / e - a @ c) ** 2).sum()


def curve(axis, t, y, solid):
    """The fitted curve, dashed outside the data to which it was fitted."""
    axis.plot(year(t), np.where(solid, y, np.nan), color=INK, lw=0.9)
    axis.plot(year(t), np.where(solid, np.nan, y), color=INK, lw=0.9, ls=DASHED)


def j060604_infrared(axis, wise, spherex, t):
    """The sinusoid is fitted to the WISE epochs alone; its period is the best of 600 to 750 d."""
    e = np.hypot(wise.error.values, 0.02)
    periods = np.arange(600, 750, 0.1)
    chi2 = np.array([fit(wise.mjd.values, wise.value.values, e, p, 58450)[1] for p in periods])
    period = periods[chi2.argmin()]
    c, _ = fit(wise.mjd.values, wise.value.values, e, period, 58450)
    good = periods[chi2 < chi2.min() + max(1, chi2.min() / 20)]
    print(f"J060604, WISE alone: period {period:.1f} d ({good[0]:.1f} to {good[-1]:.1f}), mean excess {c[0]:.3f} mJy, semi-amplitude {np.hypot(*c[1:]):.3f} mJy")
    curve(axis, t, waves(t, period, 58450) @ c, t <= wise.mjd.max() + 20)
    axis.errorbar(year(spherex.mjd), spherex.value, spherex.error, fmt="o", ms=2.8, color=BLUE, mfc="white", mew=0.7, lw=0.6, label="SPHEREx, scaled to W2")
    axis.errorbar(year(wise.mjd), wise.value, wise.error, fmt="s", ms=4, color=ORANGE, lw=0.8, label="WISE and NEOWISE W2", zorder=4)
    first = np.arange(day(2010), day(2010) + 670.8, 0.5)
    maxima = np.arange(first[(waves(first, period, 58450) @ c).argmax()], day(2027.0), period)
    for number, m in enumerate(maxima, 1):
        axis.text(year(m), 0.765, str(number), ha="center", fontsize=8, color=GREY)
    axis.set(ylim=(0, 0.98), ylabel="W2 excess (mJy)")
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[::-1], labels[::-1], frameon=False, ncol=2, fontsize=8.5, loc="upper right", borderaxespad=0.2)
    axis.text(0.008, 0.9, "(a) J060604, infrared, 671 d", transform=axis.transAxes)


def j060604_optical(axis, points):
    """The line was fitted to the single Gaia transits (range `gaia`): a linear trend and a sinusoid of 670.8 d."""
    trend, cosine, sine = 0.00883901, 0.00812944, 0.00112855
    gaia, everything = (56966.34, 58851.78), (56653.32, 59239.49)
    t = np.arange(everything[0] - 20, everything[1] + 20, 3.0)
    x = 2 * np.pi * (t - 59118.7) / 670.8
    curve(axis, t, 100 * (trend * (t - 57500) / 1e3 + cosine * np.cos(x) + sine * np.sin(x)), (t >= gaia[0]) & (t <= gaia[1]))
    for source, label, style in (("Gaia G", "Gaia $G$", dict(fmt="o", color=GREY, ms=2.8, lw=0.7, zorder=2)), ("DECam", "DECam", dict(fmt="s", color=BLUE, ms=3.6, mec="white", mew=0.3, lw=0.8, zorder=3)),
                                 ("SkyMapper", "SkyMapper", dict(fmt="^", color=ORANGE, ms=3.6, mec="white", mew=0.3, lw=0.8, zorder=3))):
        q = points[points.source == source]
        axis.errorbar(year(q.mjd), 100 * q.value, 100 * q.error, label=label, **style)
    axis.set(ylim=(-2.9, 4.4), ylabel="Flux change (per cent)")
    axis.legend(frameon=False, ncol=1, fontsize=8.5, loc="center right", borderaxespad=0.3)
    axis.text(0.008, 0.86, "(b) J060604, optical", transform=axis.transAxes)


def other(axis, star, points, t, period, both, limits, label):
    """The sinusoid is fitted to WISE, or to WISE and SPHEREx together (`both`)."""
    wise, spherex = (points[(points.star == star) & (points.source == s)] for s in ("WISE W2", "SPHEREx"))
    x, y, e = wise.mjd.values, wise.value.values, np.hypot(wise.error, 0.03 * (wise.value + PHOTOSPHERE[star])).values
    if both:
        x, y, e = np.r_[x, spherex.mjd], np.r_[y, spherex.value], np.r_[e, np.hypot(spherex.error, 0.03)]
    c, _ = fit(x, y, e, period)
    print(f"{star}: mean excess {c[0]:.3f} mJy, semi-amplitude {np.hypot(*c[1:]):.3f} mJy at {period:.0f} d")
    curve(axis, t, waves(t, period) @ c, t <= wise.mjd.max() + 20)
    axis.errorbar(year(wise.mjd), wise.value, wise.error, fmt="s", ms=4, color=ORANGE, lw=0.8, zorder=4)
    axis.errorbar(year(spherex.mjd), spherex.value, spherex.error, fmt="o", ms=3.4, color=BLUE, mfc="white", mew=0.8, lw=0.8, zorder=5)
    axis.set(ylim=limits, ylabel="W2 excess (mJy)")
    axis.text(0.008, 0.86, label, transform=axis.transAxes)


def main():
    use(9, xtick_top=True, ytick_right=True, axes_edgecolor=INK, xtick_color=INK, ytick_color=INK)
    points, t = table("timeline"), np.arange(day(2009.9), day(2027.6), 3.0)
    first = points[points.star == "J060604"]
    figure, axes = plt.subplots(4, 1, figsize=(7.05, 7.0), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[1.5, 1, 1, 1]))
    j060604_infrared(axes[0], first[first.source == "WISE W2"], first[first.source == "SPHEREx"], t)
    j060604_optical(axes[1], first[first.quantity == "relative_change"])
    other(axes[2], "J212512", points, t, 554.0, True, (0.8, 1.98), "(c) J212512, infrared, 554 d")
    other(axes[3], "J090214", points, t, 1130.0, False, (0.72, 1.72), "(d) J090214, infrared, 1130 d")
    axes[3].set(xlim=(2009.7, 2027.6), xlabel="Year")
    axes[3].set_xticks(range(2010, 2028, 2))
    axes[3].minorticks_on()
    save(figure, "timeline")


if __name__ == "__main__":
    main()
