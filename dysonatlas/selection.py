"""The strict and the relaxed selection of the paper, applied to the 7950 fitted stars.

The strict selection looks for swarms at one temperature, the relaxed one accepts any sum of blackbodies between 60 and 1500 K and measures the
residual of the fit around that sum. All other criteria are the same (paper, table of the selection criteria). A star that meets them also needs
N x p_radio < 0.1. N is the number of chance alignments with a red source as close and as bright as this one that is expected in the whole survey, and
p_radio is the share of comparable galaxies that are as faint in the radio as the star.

A count of zero is not a rate of zero. Red sources in the comparison fields are used only if they are fainter than W3 = 8, and N counts those
brighter than the excess + 0.1 mag, so an excess brighter than about 7.9 always finds none. N and the product keep the measured value. Beside them
stand `N_upper` and `product_upper`, for which a count of zero is replaced by its 95 per cent upper limit, -ln(0.05) sources in the area of the
fields. The criteria use the measured values; chance_upper_limits.csv lists what would change.

The criterion on the SPHEREx spectrum rejects a star that shows a hydrocarbon band or whose spectrum a galaxy fits better than one blackbody. The
second comparison is unfair to a star with several temperatures. The seven stars concerned are therefore judged by the class of their
complete spectrum and the calibrated comparison with galaxies (dysonatlas.classes) and pass if a class describes them and no galaxy is better. This was
corrected after the results were known; `several=False` in LIMITS gives the earlier version.

Input: selection.parquet (one row per star), galaxy_fields.parquet (WISE sources in 14 fields without bright stars), artificial_swarms.parquet (3000
swarms added to survey stars), spectrum_criterion.csv (why a star failed the criterion on the spectrum) and classes.csv from dysonatlas.classes.

    python -m dysonatlas.selection

Output: strict_selection.csv, relaxed_selection.csv, relaxed_but_variable.csv (stars that miss the relaxed selection only because their light
varies), selection_steps.csv (stars left after each step), selection_sensitivity.csv (changes when one limit moves), chance_upper_limits.csv
and completeness.csv (share of the artificial swarms that both selections keep).
"""
import argparse

import numpy as np
import pandas as pd

from .config import data, earlier, results

LIMITS = dict(
    excess=5,                # sigma, at 12 micron
    fraction=0.01,           # infrared over visible luminosity
    temperature=(100, 700),  # K
    rms=0.2,                 # mag, scatter of the four WISE magnitudes around the model
    second_temperature=9,    # gain in chi-squared through a second blackbody ...
    w2_excess=3,             # ... together with this excess at 4.6 micron (sigma)
    colours=3,               # K-W2 and W1-W2 within this many sigma of normal dwarfs: no second temperature needed
    mixture=9,               # chi-squared of the best mixture of blackbodies
    galaxies=3,              # chance alignments in the whole survey
    radio=4,                 # sigma
    w1_scatter=0.04, w2_scatter=0.045, fade=0.15,  # mag
    absolute_g=1.5,
    product=0.1,
    several=True)            # compare stars with several temperatures with several blackbodies
SURVEY_STARS = 48.4e6
MATCH_RADIUS = 0.5  # arcsec
LARGEST_AREA = 4.0  # in units of the match circle; also used where the position was not measured
FIELD_AREA = 14 * np.pi * 0.75**2  # square degrees
FROM_ZERO = -np.log(0.05)  # 95 per cent upper limit on the expected number where none was counted
ONE_LOCAL = 0.186728  # `local_count` of a single red source in the five fields around a star
RADIO_FLOOR = 1 / 260  # 260 comparison galaxies

# ---- broad-band blackbodies (colour corrections of Wright et al. 2010), used to check dysonatlas.bands ----
_T = np.array([100, 141, 200, 283, 400, 566, 800, 1131, 2000])
_CORRECTION = np.array([
    [17.2062, 4.0882, 2.0577, 1.3917, 1.1316, 1.0263, 0.9884, 0.9761, 0.98],
    [3.9096, 1.9739, 1.3448, 1.1124, 1.0229, 0.9919, 0.9853, 0.9866, 0.99],
    [2.6588, 1.4002, 1.0006, 0.8791, 0.8622, 0.8833, 0.9125, 0.9386, 0.965],
    [1.0032, 0.9852, 0.9833, 0.9865, 0.9903, 0.9935, 0.9958, 0.9971, 0.998]])
_WAVELENGTH = np.array([3.3526, 4.6028, 11.5608, 22.0883])
_ZERO_POINT = np.array([309.54, 171.787, 31.674, 8.363])  # Jy, for F_nu = constant
_ZERO_POINT_RED = np.array([306.682, 170.663, 29.045, 8.284])  # Jy, for F_nu ~ nu^-2, to which the corrections refer


def wise_blackbody(temperature):
    """Quoted WISE fluxes of a blackbody, arbitrary scale."""
    log_t, log_c = np.log(_T), np.log(_CORRECTION)
    if temperature >= 100:
        correction = [np.interp(np.log(temperature), log_t, c) for c in log_c]
    else:
        correction = [c[0] + (c[0] - c[1]) / np.log(1.41) * np.log(100 / temperature) for c in log_c]
    x = 14387.77 / (_WAVELENGTH * temperature)
    return _WAVELENGTH**-3.0 / np.expm1(x) * np.exp(correction) * _ZERO_POINT / _ZERO_POINT_RED


# ---- chance alignments ----
def field_galaxies(stars, galaxies, upper=False):
    """Galaxies with the brightness and colours of each excess expected within 0.5 arcsec of any survey star.

    `upper` replaces a count of zero by its 95 per cent upper limit. The limit holds for sources that look like points: the fields
    also have seven red sources with W3 between 7.0 and 8, six of them resolved nearby galaxies, which are not counted."""
    g = galaxies[(galaxies.w2 - galaxies.w3 > 1.6) & (galaxies.w3 > 8)]
    w3, w23, w34 = g.w3.to_numpy(), (g.w2 - g.w3).to_numpy(), (g.w3 - g.w4).to_numpy()
    error, has_w4 = g.w4_error.fillna(0.2).to_numpy(), (g.w4.notna() & g.w4_error.notna()).to_numpy()
    out = []
    for s in stars.itertuples():
        if not np.isfinite(s.excess_w3mag):
            out.append(np.nan)
            continue
        similar = abs(w3 - min(s.excess_w3mag, 10.6)) < 0.6
        colour = np.where(has_w4, abs(w34 - s.excess_w3w4) < 2 * np.hypot(s.excess_w3w4_error, error), True)
        n = max(similar.sum(), 1)
        share = max((similar & (w23 >= s.excess_w2w3_low) & colour).sum() / n, 1 / n)
        count = (w3 < min(s.excess_w3mag, 11.2) + 0.1).sum()
        density = (FROM_ZERO if upper and count == 0 else count) / FIELD_AREA
        density *= 10 ** (0.6 * max(s.excess_w3mag - 11.1, 0))  # Euclidean counts beyond the catalogue
        out.append(density * share * np.pi * (MATCH_RADIUS / 3600) ** 2 * SURVEY_STARS)
    return np.array(out)


def chance(s, field="field_count", local="local_count"):
    """N within the measured 95 per cent limit on the position, and N x p_radio.

    N uses the larger of two densities, that of galaxies in the comparison fields and that of
    all red sources near the star. Where the second was not measured, N rests on the galaxies alone;
    main() stops if this concerns a star without a sign of youth that has neither a status nor a line in rejected.csv. The area is capped at a radius of 1 arcsec, and
    a star whose position was not measured gets this largest area, as in dysonatlas.status."""
    area = s["area"] = (np.minimum(s.position_u95 / MATCH_RADIUS, 2) ** 2).fillna(LARGEST_AREA)
    n = np.fmax(s[field], s[local]) * area
    return n, n * s.p_radio.fillna(1).clip(lower=RADIO_FLOOR)


# ---- the rules ----
def described_by_several(s):
    """Stars that failed the criterion on the spectrum only through a galaxy, and that pass the calibrated comparison.

    They show no band, belong to class I or II, and no galaxy fits better than the model of their class."""
    listed = pd.read_csv(data("spectrum_criterion.csv")).query("reason == 'galaxy'")
    found = pd.read_csv(earlier("classes.csv"))
    found = found[found.kind.isin(["I", "II"]) & ~found.galaxy_better]
    return s.index.isin(listed.source_id[listed.star.isin(found.star)])


STEPS = ["excess", "smooth", "place", "dwarf", "chance", "images", "steady", "radio", "spectrum", "cause", "measured", "product"]
COLUMNS = ["name", "f", "T", "rms", "mixture_rms", "mixture_chi2", "absolute_g", "position_offset", "position_u95", "w1_scatter", "w2_scatter", "N", "p_radio", "product", "N_upper", "product_upper", "upper_limit", "one_temperature", "caution"]


def criteria(s, limits=None):
    """One column per criterion. A value that was not measured does not remove a star before the step `measured`."""
    lim, met = {**LIMITS, **(limits or {})}, pd.DataFrame(index=s.index)
    met["excess"] = (s.w3_excess_sigma > lim["excess"]) & (s.f >= lim["fraction"]) & (s.mixture_rms < lim["rms"])
    met["smooth"] = s.mixture_chi2 < lim["mixture"]
    met["place"] = s.point_source_at_star & ~s.artefact_flag
    met["dwarf"] = s.absolute_g > lim["absolute_g"]
    met["chance"] = (s.field_count * (s.position_u95 / MATCH_RADIUS) ** 2).fillna(s.field_count) < lim["galaxies"]
    met["images"] = s.image_note.isna()
    met["steady"] = ~((s.w1_scatter > lim["w1_scatter"]) | (s.w2_scatter > lim["w2_scatter"]) | (s[["fade_w1", "fade_w2"]].max(axis=1) > lim["fade"]))
    met["radio"] = ~(s.radio_sigma > lim["radio"])
    met["spectrum"] = ~s.galaxy_or_hydrocarbons | (s.described_by_several & lim["several"])
    met["cause"] = s.cause_note.isna()
    met["measured"] = s.position_offset.notna() & s.w2_scatter.notna()
    met["product"] = chance(s)[1] < lim["product"]
    return met[STEPS]


def strict(s, met, limits=None):
    """The strict selection without the product: the criteria of the relaxed one, and one temperature between 100 and 700 K.

    A second temperature only counts if the excess at 4.6 micron also shows against normal
    dwarfs of the same colour and luminosity, because model atmospheres err for cool stars."""
    lim = {**LIMITS, **(limits or {})}
    normal = (s.k_w2_sigma <= lim["colours"]) & (s.w1_w2_sigma <= lim["colours"])
    two = (s.second_component_gain > lim["second_temperature"]) & (s.second_component_sigma > lim["w2_excess"]) & ~normal
    return met.drop(columns="product").all(axis=1) & (s.rms < lim["rms"]) & s["T"].between(*lim["temperature"]) & ~two


VARIANTS = [("as in the paper", {}), *[(f"f >= {x}", dict(fraction=x)) for x in (0.0025, 0.01)], *[(f"product < {x}", dict(product=x)) for x in (0.03, 0.3)],
            *[(f"scatter at 4.6 micron <= {x}", dict(w2_scatter=x)) for x in (0.03, 0.06)], *[(f"second temperature: gain > {x}", dict(second_temperature=x)) for x in (6, 12)],
            ("no exemption for normal colours", dict(colours=-np.inf)), ("chance galaxies < 1", dict(galaxies=1)),
            ("spectrum compared with one temperature only", dict(several=False))]


def sensitivity(s):
    """Stars gained and lost when one limit moves. Stars with a sign of youth are left out."""
    rows, base = [], None
    for label, limits in VARIANTS:
        met = criteria(s, limits)
        kept = strict(s, met, limits) & s.caution.isna()
        found = [set(s.name[x]) for x in (kept & met["product"], met.all(axis=1) & s.caution.isna())]
        base = base or found
        gained, lost = ([" ".join(sorted(x)) for x in pair] for pair in ([a - b for a, b in zip(found, base)], [b - a for a, b in zip(found, base)]))
        rows.append(dict(rule=label, strict_without_product=int(kept.sum()), strict=len(found[0]), strict_gained=gained[0], strict_lost=lost[0],
                         relaxed=len(found[1]), relaxed_gained=gained[1], relaxed_lost=lost[1]))
    return pd.DataFrame(rows)


def radio_of_real_stars(s, met):
    """p_radio of the real stars that meet all criteria other than those on radio emission and chance. A value that was not measured counts as 1."""
    return s.p_radio[met.drop(columns=["radio", "product"]).all(axis=1)].fillna(1).clip(lower=RADIO_FLOOR).to_numpy()


def recovery(a, p_radio):
    """Share of the artificial swarms that the strict and the relaxed selection keep, with N x p_radio < 0.1 as for real stars.

    The swarms have no radio measurement. Each one therefore counts with the share of the values `p_radio`, those of real stars that meet
    the other criteria, for which its product is below the limit (these values do not depend on N: rank correlation 0.07).
    The columns that end in `before_product` leave this last criterion out. Red sources around the star, images and
    spectra were not simulated, and the swarms do not vary, so the shares are still upper estimates."""
    lim = LIMITS
    silent = np.sort(lim["product"] / p_radio)  # the largest N with which each real value of p_radio passes
    passes = 1 - np.searchsorted(silent, a.galaxies_within_position.fillna(np.inf).to_numpy(), side="right") / len(silent)
    kept = a.fitted & (a.w3_excess_sigma > lim["excess"]) & (a.f >= lim["fraction"]) & (a.mixture_chi2 < lim["mixture"]) & (a.position_sigma < 3)
    kept &= (a.galaxies_within_position < lim["galaxies"]) & (a.absolute_g > lim["absolute_g"]) & ~((a.w1_scatter > lim["w1_scatter"]) | (a.w2_scatter > lim["w2_scatter"]))
    two = (a.second_component_gain > lim["second_temperature"]) & (a.second_component_sigma > lim["w2_excess"])
    a = a.assign(strict=kept & (a.rms < lim["rms"]) & a["T"].between(*lim["temperature"]) & ~two, relaxed=kept & (a.mixture_rms < lim["rms"]),
                 fraction=pd.cut(a.f_true, [0, 0.03, 0.1, 0.3, 1], labels=["0.01-0.03", "0.03-0.1", "0.1-0.3", "0.3-1"]).astype(str))
    a = a.assign(strict_all=a.strict * passes, relaxed_all=a.relaxed * passes)
    line = lambda g: (len(g), g.strict_all.mean(), g.relaxed_all.mean(), g.strict.mean(), g.relaxed.mean())
    rows = [("all", "all", *line(a))]
    for (several, f), g in a.groupby(["several_temperatures", "fraction"]):
        rows.append(("several" if several else "one", f, *line(g)))
    return pd.DataFrame(rows, columns=["temperatures", "true_f", "swarms", "strict", "relaxed", "strict_before_product", "relaxed_before_product"])


def upper_limits(s, kept):
    """What changes at the limit of the product if a count of zero is replaced by its upper limit.

    `kept` are the stars of both selections with a product below 0.1, and those without a sign of youth that miss the relaxed selection
    only because their light varies. The stars of the vetting sample are added.
    `product_upper` replaces a zero of the comparison fields, `product_upper_both` also a zero around the star."""
    listed = pd.read_csv(data("status/stars.csv"), dtype={"source_id": "int64"}).query("group == 'star'").set_index("source_id")
    t = s[kept | s.index.isin(listed.index)].copy()
    t["local_count_upper"] = t.local_count.where(t.local_count != 0, FROM_ZERO * ONE_LOCAL)
    t["product_upper_both"] = chance(t, "field_count_upper", "local_count_upper")[1]
    t["star"] = t.index.map(listed.star).fillna("")
    for c in ("product_upper", "product_upper_both"):
        t[c.replace("product", "changes_with")] = (t["product"] < LIMITS["product"]) & (t[c] >= LIMITS["product"])
    return t[["name", "star", "caution", "excess_w3mag", "field_count", "local_count", "area", "p_radio", "N", "product", "upper_limit",
              "N_upper", "product_upper", "product_upper_both", "changes_with_upper", "changes_with_upper_both"]].sort_values("product_upper_both", ascending=False)


def load():
    """All fitted stars, with the number of chance galaxies counted from the comparison fields."""
    s = pd.read_parquet(data("selection.parquet")).set_index("source_id")
    galaxies = pd.read_parquet(data("galaxy_fields.parquet"))
    s["field_count"], s["field_count_upper"] = (field_galaxies(s, galaxies[~galaxies.fragment], upper) for upper in (False, True))
    s["N"], s["product"] = chance(s)
    s["N_upper"], s["product_upper"] = chance(s, "field_count_upper")
    s["upper_limit"] = s.field_count == 0
    s["described_by_several"] = described_by_several(s)
    s["one_temperature"] = s.rms < LIMITS["rms"]
    return s


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    s = load()
    met = criteria(s)
    one = strict(s, met)
    t = s[one]
    t[COLUMNS].sort_values("product").to_csv(results("strict_selection.csv"))
    print(len(t), "stars meet the strict criteria before the product,", int(t.caution.isna().sum()), "of them without a sign of youth; product below",
          LIMITS["product"], "for", int((t.caution.isna() & (t["product"] < LIMITS["product"])).sum()))
    table = sensitivity(s)
    table.to_csv(results("selection_sensitivity.csv"), index=False)
    print(table.to_string(index=False))

    left, rows = pd.Series(True, index=s.index), [("fitted", len(s), int((s.f > 0.1).sum()))]
    for step in STEPS:
        left &= met[step]
        rows.append((step, int(left.sum()), int((left & (s.f > 0.1)).sum())))
    passed = pd.DataFrame(rows, columns=["criterion", "stars_left", "with_f_above_0.1"])
    passed.to_csv(results("selection_steps.csv"), index=False)
    s[left][COLUMNS].sort_values("product").to_csv(results("relaxed_selection.csv"))
    varying = met.drop(columns="steady").all(axis=1) & ~met.steady
    s[varying][COLUMNS].sort_values("product").to_csv(results("relaxed_but_variable.csv"))
    zeros = upper_limits(s, left | (varying & s.caution.isna()) | (one & met["product"]))
    zeros.to_csv(results("chance_upper_limits.csv"))
    print(int(zeros.upper_limit.sum()), "of", len(zeros), "stars have no galaxy in the comparison fields; above the limit of the product with the upper limit:",
          " ".join(zeros.name[zeros.changes_with_upper]) or "none", "; with an upper limit for zero sources around the star too:", " ".join(zeros.name[zeros.changes_with_upper_both]) or "none")
    share = recovery(pd.read_parquet(data("artificial_swarms.parquet")), radio_of_real_stars(s, met))
    share.to_csv(results("completeness.csv"), index=False)
    print(passed.to_string(index=False))
    print(share.round(3).to_string(index=False))
    kept, missing = left | one | varying, s.local_count.isna()
    stated = set(pd.concat([pd.read_csv(data(n), dtype={"source_id": "int64"}).source_id for n in ("status/stars.csv", "rejected.csv")]))
    print(int((kept & missing).sum()), "of the stars kept above have no count of red sources around them (local_count);", int((kept & missing & s.caution.notna()).sum()), "of them show a sign of youth")
    unknown = kept & missing & s.caution.isna() & (s["product"] < LIMITS["product"]) & ~s.index.isin(stated)
    if unknown.any():
        raise SystemExit("no count of red sources, no status and no reason: " + " ".join(s.name[unknown]))
    print("of the", int(varying.sum()), "variable stars", int((varying & (s.images_seen == True)).sum()), "have images inspected by eye and",  # noqa: E712
          int((varying & s.radio_sigma.isna()).sum()), "have no radio measurement")
    print(int(varying.sum()), "more stars miss the relaxed selection only because their light varies;", int((varying & (s.f > 0.1)).sum()), "of them have f > 0.1")


if __name__ == "__main__":
    main()
