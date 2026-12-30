"""SEDs of the unexplained sources with the best fit of a star and one or two blackbodies (template set of ten comparison stars): first the Dyson
sphere candidates, below them the warm-excess sources, each sorted by fractional luminosity.

The fits are those of the primary pipeline (dysonatlas.pipelines). Needs status.csv from dysonatlas.status.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from ..bands import GRID, Bands, blackbody
from ..fitting import CENTRES, TEMPERATURES, WISE
from ..outcome import listed
from ..pipelines import extinction, make
from .style import AMBER, BLUE, GREY, INK, RED, plt, save, use

WISE_WAVE = np.array([3.353, 4.603, 11.561, 22.088])
DASH = (0, (4, 1.6))
N = len(CENTRES)
COLUMNS = (6, 4)  # panels in a row for the two groups


def fit(star, several):
    """The best fit of one star and its data."""
    s, _ = make(star)
    x = s.sets[10]
    f = x["fit"](np.nan_to_num(x["y"]))
    places = x["fit"].pairs[int(f["t2"][0])] if several else (int(f["t1"][0]),)
    return x, f["coef2" if several else "coef1"][0], [TEMPERATURES[k] for k in places]


def draw(axis, r, a0, bands, wave):
    several = r.infrared_class == "II"
    x, c, temperatures = fit(r.star, several)
    centres = np.log(np.r_[CENTRES, WISE_WAVE[2:]])
    star = np.r_[c[0] * x["star"] + c[1] * x["scale"] * np.log(CENTRES / 2) * x["star"], (c[0] + 0.6 * c[1] * x["scale"]) * x["broad"][2:4]]
    star = np.exp(np.interp(np.log(wave), centres, np.log(star)))
    star = np.where(wave > 4.6, np.interp(4.6, wave, star) * (4.6 / wave) ** 2, star)
    bodies = [k * blackbody(wave, t) / blackbody(12.0, t) for k, t in zip(c[2:], temperatures)]
    axis.plot(wave, star, color=GREY, lw=0.9)
    for body, colour in zip(bodies, (AMBER, RED)):
        axis.plot(wave, body, color=colour, lw=1, ls=DASH)
    total = star + sum(bodies)
    axis.plot(wave, total, color=INK, lw=0.7)

    y, e = x["y"][:N], x["fit"].error[:N]
    ok = np.isfinite(y)
    axis.errorbar(CENTRES[ok], y[ok], np.minimum(e[ok], 0.7 * abs(y[ok])), fmt="o", ms=1.7, color=BLUE, mew=0, elinewidth=0.5, zorder=3)
    # the excess in the WISE bands is drawn at the wavelength of the band: colour correction with the fitted blackbodies
    y, e = x["y"][N:N + 4], x["fit"].error[N:N + 4]
    bare = (c[0] + 0.6 * c[1] * x["scale"]) * x["broad"][:4]
    dim = 10 ** (-0.4 * a0 * extinction(GRID))
    quoted = sum(k * np.array([bands.flux(blackbody(GRID, t) * dim, b) for b in WISE]) / blackbody(12.0, t) for k, t in zip(c[2:], temperatures))
    correction = sum(k * blackbody(WISE_WAVE, t) / blackbody(12.0, t) for k, t in zip(c[2:], temperatures)) / quoted
    y = bare + (y - bare) * correction
    axis.errorbar(WISE_WAVE, y, np.minimum(e * np.where(WISE_WAVE > 5, correction, 1), 0.7 * abs(y)), fmt="D", ms=3.2, color=INK, mfc="white", mew=0.8, elinewidth=0.7, zorder=4)

    high, low = np.nanmax(total), min(star[np.argmin(abs(wave - 22))] * 0.45, np.nanmin(y) * 0.5)
    axis.set(xscale="log", yscale="log", xlim=(0.95, 30), ylim=(max(low, high / 3e3), high * 22))
    axis.minorticks_off()
    axis.set_xticks([1, 3, 10], ["1", "3", "10"])
    axis.tick_params(length=2.2, pad=1.8, labelsize=6.8, width=0.5)
    # every decade, except those so close to the edge that their labels would touch the next panel
    bottom, top = np.log10(axis.get_ylim())
    margin = 0.05 * (top - bottom)
    axis.yaxis.set_major_locator(FixedLocator([10.0**k for k in range(int(np.ceil(bottom + margin)), int(np.floor(top - margin)) + 1)]))
    if not r.candidate:
        axis.set_facecolor("#f3efe8")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "$10^3$" if abs(v - 1000) < 1 else f"{v:g}"))
    heat = f"{r.two_Tcool:.0f} + {r.two_Twarm:.0f} K" if several else f"{r.one_T:.0f} K"
    axis.text(0.04, 0.955, r.star, transform=axis.transAxes, va="top", fontsize=7.8, fontweight="bold", color="#1f5fa8" if r.candidate else INK)
    axis.text(0.965, 0.955, f"$f$ = {r.f:.3f}\n{heat}", transform=axis.transAxes, va="top", ha="right", fontsize=7.2, linespacing=1.1)


def main():
    use(8, axes_linewidth=0.5)
    stars = listed("unexplained")
    stars["candidate"] = stars.category == "Dyson sphere candidate"
    stars["f"] = np.where(stars.infrared_class == "I", stars.one_f, stars.two_f)
    stars = stars.sort_values(["candidate", "f"], ascending=False)
    parts = [stars[stars.candidate], stars[~stars.candidate]]
    rows = [-(-len(p) // n) for p, n in zip(parts, COLUMNS)]
    figure = plt.figure(figsize=(7.1, 6.3))
    blocks = figure.add_gridspec(2, 1, height_ratios=rows, left=0.060, right=0.995, top=0.952, bottom=0.058, hspace=0.095)
    bands, wave = Bands(), np.geomspace(1.08, 30, 400)
    for block, part, row, column in zip(blocks, parts, rows, COLUMNS):
        axes = block.subgridspec(row, column, wspace=0.225 if column > 4 else 0.165, hspace=0.07).subplots(sharex=True, squeeze=False)
        for axis, r in zip(axes.flat, part.itertuples()):
            draw(axis, r, r.A0, bands, wave)
        for axis in axes.flat[len(part):]:
            axis.set_visible(False)
    handles = [Line2D([], [], marker="o", ms=2.6, color=BLUE, lw=0, label="SPHEREx"), Line2D([], [], marker="D", ms=3.6, mfc="white", color=INK, lw=0, label="WISE"),
               Line2D([], [], color=GREY, lw=1, label="photosphere"), Line2D([], [], color=AMBER, lw=1.1, ls=DASH, label="blackbody"),
               Line2D([], [], color=RED, lw=1.1, ls=DASH, label="second blackbody"), Line2D([], [], color=INK, lw=0.8, label="total")]
    figure.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.52, 1.003), columnspacing=1.6, handlelength=2)
    figure.supxlabel(r"Wavelength ($\mu$m)", fontsize=9, y=0.003)
    figure.supylabel("Flux density (mJy)", fontsize=9, x=0.008)
    save(figure, "gallery")


if __name__ == "__main__":
    main()
