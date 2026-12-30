"""Selection of the sources from the input catalogue to the vetting outcome.

The numbers of the last steps are counted from the tables of this repository. Those of the first steps come from the searches of the Gaia and
WISE catalogues, whose lists are too large to be included; they are written in EARLIER.
"""
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from ..config import data, earlier
from ..outcome import table as outcome
from ..selection import criteria, load, strict
from .style import BLUE, ORANGE, plt, save, use

GREY = "#555555"
EARLIER = dict(input="48.4 million", fits="8.8 million", clean="407,117", strong="23,183", centred="3870")


def numbers():
    stars = load()
    met = criteria(stars)
    first, wide = strict(stars, met), met.all(axis=1)
    varying = met.drop(columns="steady").all(axis=1) & ~met.steady
    old = stars.caution.isna()
    place = outcome()
    vetted = pd.read_csv(earlier("status.csv")).query("group == 'star'").status.value_counts()
    rejected = place.place.str.startswith("rejected").sum()
    unmeasured = (place.selections == "position or variability not measured").sum()
    counts = dict(tested=len(pd.read_parquet(data("tested_stars.parquet"), columns=["source_id"])), fitted=len(stars), strict=first.sum(), relaxed=wide.sum(), variable=varying.sum(),
                  strict_old=(first & old & met["product"]).sum(), relaxed_old=(wide & old).sum(), variable_old=(varying & old).sum(), unmeasured=unmeasured,
                  added=(place.fails != "").sum(), inspected=len(place), rejected=rejected, vetted=vetted.sum(),
                  unexplained=vetted["unexplained"], ambiguous=vetted["ambiguous"], natural=vetted["natural origin"])
    return EARLIER | {k: f"{v:,}" if v > 9999 else str(v) for k, v in counts.items()}


def main():
    n = numbers()
    use(8.6)
    figure, axis = plt.subplots(figsize=(7.05, 4.35))
    axis.set(xlim=(0.4, 104), ylim=(0, 62))
    axis.axis("off")
    figure.subplots_adjust(0, 0, 1, 1)

    def box(x, y, width, height, number, text, colour=GREY, fill="white"):
        axis.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0,rounding_size=.9", fc=fill, ec=colour, lw=1))
        axis.text(x, y + height * 0.19, number, ha="center", va="center", fontsize=10, weight="bold")
        axis.text(x, y - height * 0.2, text, ha="center", va="center", fontsize=7.7, linespacing=1.0)

    def arrow(start, end, colour=GREY):
        axis.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=colour, shrinkA=0, shrinkB=0, mutation_scale=8))

    line = lambda x, y: axis.plot(x, y, color=GREY, lw=0.9)
    note = lambda x, y, text: axis.text(x, y, text, fontsize=7.2, va="center", color=GREY, ha="left", linespacing=1.0)

    # left: the survey
    heights = (57, 46.5, 36, 25.5, 15)
    for y, key, text in zip(heights, EARLIER, ("stars with a parallax and W3", "fitted with star + blackbody", "dwarfs with a clean excess", "strong excess, no known origin", "source centred on the star")):
        box(13, y, 24, 7.4, n[key], text)
    for a, b in zip(heights[:-1], heights[1:]):
        arrow((13, a - 3.7), (13, b + 3.7))
    box(13, 4.2, 24, 5.6, n["tested"], "with the lists of our other searches")
    arrow((13, heights[-1] - 3.7), (13, 7))
    box(38, 4.2, 18, 5.6, n["fitted"], "after a wide first cut")
    arrow((25, 4.2), (29, 4.2))

    # middle: the selections
    for x, text in ((52, "Selection criteria"), (74.5, "No evidence of youth")):
        axis.text(x, 60.3, text, ha="center", fontsize=8.6, color=GREY)
    line([38, 38], [7, 52])
    for y, key, text, text_old, colour in ((52, "strict", "meet the strict criteria\n(steady, one temperature)", "and chance\nalignment unlikely", BLUE),
                                           (41, "relaxed", "meet the relaxed criteria\n(several temperatures)", f"including the\n{n['strict_old']} above", BLUE),
                                           (30, "variable", "relaxed, but variable\nin W1 or W2", "variable", ORANGE)):
        box(52, y, 23, 8.6, n[key], text, colour)
        box(74.5, y, 16, 8.6, n[key + "_old"], text_old, colour)
        arrow((38, y), (40.5, y))
        arrow((63.5, y), (66.5, y))
    arrow((74.5, 47.7), (74.5, 45.3), BLUE)
    box(63, 18.8, 21, 6.4, n["unmeasured"], "position or variability\nnot measurable")
    box(63, 10.6, 21, 6.4, n["added"], "added by hand,\nmiss one to three criteria")

    # right: the vetting
    line([84.5, 84.5], [10.6, 41])
    for x, y in ((82.5, 41), (82.5, 30), (73.5, 18.8), (73.5, 10.6)):
        line([x, 84.5], [y, y])
    arrow((84.5, 35.5), (86.5, 35.5))
    box(93, 35.5, 13, 8.6, n["inspected"], "inspected\nindividually")
    arrow((93, 31.2), (93, 26.5))
    note(94, 29, f"{n['rejected']} rejected")
    box(93, 23, 13, 7, n["vetted"], "vetted uniformly")
    arrow((93, 19.5), (93, 12.9))
    note(94, 16.2, f"{n['ambiguous']} ambiguous\n{n['natural']} natural")
    box(93, 8.6, 13, 8.6, n["unexplained"], "unexplained", BLUE, "#dbe8f6")
    save(figure, "funnel")


if __name__ == "__main__":
    main()
