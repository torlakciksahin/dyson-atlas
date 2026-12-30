"""The status of every star of the vetting sample and of the control stars, from the measurements in data/status and the written rules.

A star is

  natural origin  a natural origin of its infrared light is measured, and both pipelines find it
  ambiguous       no natural origin is established, but a criterion is not met: the spectrum is unclassified, a chance alignment is not
                  excluded, only one pipeline finds a natural origin, the 12 micron light is too high in one version of the fit, weak signs of
                  gas add up, the star is not a dwarf, or a value that decides was not measured. A few stars are ambiguous by individual
                  judgement; judgements.csv gives the reason
  unexplained     class I (single-temperature) or class II (multi-temperature), and none of the above

Two pipelines measured the spectra. They share the photometry and the list of comparison stars, but not the extinction law, the treatment of
errors, the temperatures or the simulations. Both measured the light at 12 micron twice: with the WISE errors of the catalogue, and with
errors enlarged by the scatter that NEOWISE saw.

Most rules were written before the measurements. Six changes were made after the results were known (class Readings below).
status_as_written.csv gives the outcome without them, status_steps.csv the effect of each.

A missing value never counts as zero or as passed. It is named in the column `not_measured`, and a star without a value for the class or for
the chance alignment is ambiguous. In the texts, sigma_c is the scatter of control stars of the same colour and brightness.

    python -m dysonatlas.status

Output: status.csv (one row per star), status_as_written.csv, status_tests.csv (which tests could have found their signature in which
star), status_steps.csv (the outcome after each change of the rules), status_controls.csv (what the same rules do to known dusty stars
and control stars). To add stars, add their rows to the tables in data/status. No star is named in this file.
"""
import argparse
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .config import data, results

# limits of the written rules
MIN_GAIN, MAX_P, MIN_SETS = 9.0, 0.01, 3   # class and galaxy: gain in chi-squared, share of simulations, sets out of five
MAX_12, MAX_BAND, MAX_H_ALPHA, MIN_LINE, MIN_REST = 3.0, 4.0, 5.0, 4.0, 3.0
MAX_RADIUS, MAX_PRODUCT, MAX_ORBIT_CHANCE = 2.0, 0.1, 0.01
MIN_MEMBERSHIP, MIN_LOW_MASS, MIN_HEIGHT = 0.9, 5, 1.0
AREA_UNIT, LARGEST_AREA, SMALLEST_RADIO = 0.5, 4.0, 1 / 260
MAX_WEAK_SIGNS = 1e-3
MIN_POWER = 0.8
NOT_COUNTED = "3.53 micron"  # its power rests on two stars whose bands no spectrum could miss, so a pass says little
MIN_SHARE_GALAXY = 0.6   # of the versions of the second pipeline that must confirm a galaxy
CLASSES = ("I", "II")
LINES = dict(Paa="Pa alpha", Brg="Br gamma", Bra="Br alpha", CO="CO 4.7 micron", ice="water ice", CO2ice="CO2 ice")
GAS = ("Paa", "Bra", "CO")
RADII = ["R_J", "R_K", "R_J_colour", "R_K_colour"]
TABLES = ("stars", "class_sets", "class_second", "surplus12", "galaxy_second", "lines", "bands", "h_alpha", "control_signs", "weak_signs", "radius", "free_mixture",
          "groups", "chance", "light", "test_power", "visir", "judgements")


@dataclass(frozen=True)
class Readings:
    """What was read in a new way after the results were seen. All False: the rules as first written."""
    counts_corrected: bool = True   # red sources that had not been counted were counted; before, a missing count was read as zero
    significance_12: bool = True    # 12 micron: a true significance above 3 in both pipelines with both error treatments makes a star ambiguous
    both_pipelines: bool = True     # a natural origin must be found by both pipelines; otherwise the star is ambiguous
    weak_signs: bool = True         # H alpha, infrared hydrogen lines and the 3.29 micron band are added up
    size_is_ambiguous: bool = True  # "not a dwarf" is no natural origin
    one_is_enough: bool = True      # 12 micron light above 3 sigma in any version, or a galaxy or line in the second pipeline alone, makes a star ambiguous
    all_evidence: bool = True       # signs that are too weak one by one count together (rows with `last_step` in judgements.csv)


FINAL = Readings()
BEFORE_LAST = Readings(one_is_enough=False, all_evidence=False)
AS_WRITTEN = Readings(True, False, False, False, False, False, False)


def load(names=TABLES):
    return {n: pd.read_csv(data(f"status/{n}.csv"), dtype={"source_id": "int64"}) for n in names}


# ---- single rules. Each takes numbers and gives a plain answer, so that each can be tested alone.

def fails(gain, p):
    """One template set speaks against one temperature, or for a galaxy."""
    return bool(gain > MIN_GAIN and p < MAX_P)


def class_of(sets):
    """Class I, class II or neither from the five template sets. None without a measurement: a set without a value may hide a failure, so it is no pass."""
    if not len(sets):
        return None
    failed, unknown = sum(fails(g, p) for g, p in zip(sets.gain, sets.p)), int((sets.gain.isna() | sets.p.isna()).sum())
    if failed < MIN_SETS:
        return "I" if failed + unknown < MIN_SETS else None
    return "II" if ((sets.p_two > MAX_P) | (sets.p_smooth > MAX_P)).sum() >= MIN_SETS else "neither"


def class_second(gain, p_gain, p_two):
    """The class in the second pipeline, which has one set of twelve comparison stars. None if no blackbody could be added to the star."""
    if gain != gain or p_gain != p_gain:
        return None
    return "I" if not fails(gain, p_gain) else "II" if p_two > MAX_P else "neither"


def light_at_12(units, sigmas, significance=True, one_is_enough=True):
    """12 micron light above every sum of blackbodies: 'origin', 'ambiguous', 'high' (a remark) or ''.

    units   the residual of the written rule with both error treatments; it is not a significance
    sigmas  true significance: both pipelines, both error treatments
    one_is_enough  one of the four significances above the limit makes the star ambiguous; before, it was a remark
    """
    units, sigmas = np.array(units, float), np.array(sigmas, float)
    if not significance:
        return "origin" if units[0] > MAX_12 else ""
    everywhere = np.isfinite(sigmas).all() and (sigmas > MAX_12).all()
    if everywhere and np.isfinite(units).all() and (units > MAX_12).all():
        return "origin"
    if everywhere or units[0] > MAX_12 or one_is_enough and (sigmas > MAX_12).any():
        return "ambiguous"
    return "high" if np.isfinite(sigmas).any() and np.nanmax(sigmas) > 2.5 else ""


def confirmed(first, second, both=True):
    """A natural origin that the primary pipeline finds: 'origin' if the second finds it too, otherwise 'ambiguous'."""
    return "" if not first else "origin" if second or not both else "ambiguous"


def line_found(sigma, control_limit, spreads, without_best):
    return bool(sigma > control_limit and spreads > MIN_LINE and without_best > MIN_REST)


def band_found(sigma, without_highest):
    return bool(sigma > MAX_BAND and without_highest > MAX_BAND)


def in_group(p_together, chance, membership, low_mass, height, p_height):
    return bool(p_together < 1e-3 and chance < 0.01 and membership > MIN_MEMBERSHIP and low_mass >= MIN_LOW_MASS and height > MIN_HEIGHT and p_height < 0.01)


def not_a_dwarf(radii):
    """Larger than two dwarf radii in J and K with both extinctions. A missing radius proves nothing."""
    r = np.array(radii, float)
    return bool(np.isfinite(r).all() and r.min() > MAX_RADIUS)


def chance_product(field_count, local_count, position_u95, p_radio):
    """Expected number of unrelated red sources in the position circle, and its product with the radio factor.

    The larger of the two counts is used. If one is missing, the other gives a lower limit: it can show that a chance
    alignment is not excluded, but not that it is. Then, or without any count, the result is NaN.
    Without a position the largest area is used, and without a radio flux the factor is 1.
    """
    area = min(position_u95 / AREA_UNIT, 2) ** 2 if position_u95 == position_u95 else LARGEST_AREA
    counts = [c for c in (field_count, local_count) if c == c]
    expected = max(counts, default=0.0) * area
    product = expected * (max(p_radio, SMALLEST_RADIO) if p_radio == p_radio else 1.0)
    return (expected, product) if len(counts) == 2 or product >= MAX_PRODUCT else (np.nan, np.nan)


def star_share_12(k, w3, a0, excess_share_k):
    """The share of the 12 micron light that comes from the star itself, from its K magnitude without the light of the excess.

    Normal dwarfs have K - W3 = 0.05; the extinction is 0.08 A0 in K and 0.04 A0 at 12 micron."""
    return 10 ** (-0.4 * (k - 0.05 - w3)) * (1 - max(excess_share_k, 0)) * 10 ** (0.4 * (0.08 - 0.04) * a0)


def starlight_factor(share):
    """How much larger the area for unrelated sources is once the light of the star at 12 micron is taken into account. Written after the
    rules and the results; it does not decide the status, only whether the test for a chance alignment counts.

    The image gives the centre of light of star and source together. If the star gives the share s of the light, a source
    at the distance d moves the centre by (1 - s) d only. A limit on the centre is therefore a wider limit on the source,
    and the area grows by 1 / (1 - s)^2."""
    return 1 / (1 - share) ** 2 if share < 1 else np.nan


def chance_product_as_first_read(field_count, local_count, position_u95, p_radio):
    """The first version: a missing count was read as zero. Kept only to show what the correction changes."""
    counts = [c for c in (field_count, local_count) if c == c]
    area = min(position_u95 / AREA_UNIT, 2) ** 2 if position_u95 == position_u95 else 1.0
    expected = max(counts, default=0.0) * area
    return expected, expected * (max(p_radio, SMALLEST_RADIO) if p_radio == p_radio else 1.0)


def weak_signs(values, control):
    """Fisher's sum of the shares of control stars with values as high. Signs that were not measured are left out; NaN if none was."""
    p = [(1 + (o >= v).sum()) / (1 + len(o)) for v, o in zip(values, control) if v == v]
    return float(chi2.sf(-2 * np.log(p).sum(), 2 * len(p))) if p else np.nan


# ---- one star

def number(x, digits=1):
    return "not measured" if x is None or x != x else f"{x:.{digits}f}"


def counted(n):
    return "no red source was counted" if n == 0 else "only one red source was counted" if n == 1 else f"only {n:.0f} red sources were counted"


def largest_sigma(p):
    """Significance of a share of simulations; 0 if there is no excess."""
    return np.nan if p != p else max(float(norm.isf(p)), 0.0) if p < 1 else 0.0


def ceiling(p):
    """Significance in words. The primary pipeline ran 4000 simulations and cannot show more than 3.5 sigma."""
    return "at least 3.5" if p < 1.01 / 4001 else number(largest_sigma(p))


class Measurements:
    """All tables, one row per star; the tables with several rows per star are split by star."""

    def __init__(self, tables=None):
        t = tables or load()
        self.t = t
        self.star = {n: d.set_index("star") for n, d in t.items() if n not in ("class_sets", "class_second", "galaxy_second", "lines", "control_signs", "visir", "judgements")}
        for n, d in self.star.items():
            if not d.index.is_unique:
                raise ValueError(f"{n}.csv has more than one row for {' '.join(d.index[d.index.duplicated()])}")
        self.rows = {n: dict(tuple(t[n].groupby("star"))) for n in ("class_sets", "class_second", "galaxy_second", "lines", "visir", "judgements")}
        self.control = {(m, s): g.value.values for (m, s), g in t["control_signs"].groupby(["measured", "sign"])}

    def one(self, table, star):
        d = self.star[table]
        return d.loc[star] if star in d.index else pd.Series(np.nan, d.columns, dtype=float)

    def many(self, table, star):
        return self.rows[table].get(star, self.t[table].iloc[:0])


def judge(star, m, how=FINAL):
    """Status, class, reason and remarks of one star. `how` says which readings are used."""
    s = m.star["stars"].loc[star]
    origin, ambiguous, remark, missing = [], [], [], []

    def put(verdict, text, second=""):
        if verdict == "origin":
            origin.append(text + (f"; second pipeline {second}" if second and how.both_pipelines else ""))
        elif verdict == "ambiguous":
            ambiguous.append(text + (f"; second pipeline {second}: not confirmed" if second else ""))
        elif verdict:
            remark.append(text)

    # class
    sets = m.many("class_sets", star)
    kinds = {k: class_of(g) for k, g in sets.groupby("mode")}
    kind = kinds.get("map")
    second = m.many("class_second", star)
    second = second[second["mode"] == "map"]
    own = class_second(second.gain.iloc[0], second.p_gain.iloc[0], second.p_two.iloc[0]) if len(second) else None
    mixture = m.one("free_mixture", star)
    if kind is None:
        ambiguous.append("unclassified: the spectrum was not measured")
    elif kind == "neither":
        wide = kinds.get("wide")
        free = "a free sum of blackbodies describes it" if mixture.sets_described >= MIN_SETS else "a free sum of blackbodies describes it once the variability is allowed for" if mixture.sets_described_enlarged >= MIN_SETS else "no sum of blackbodies describes it"
        ambiguous.append("unclassified: one temperature, two temperatures and one smooth distribution all fail" + (f"; class {wide} once the measured infrared variability is allowed for" if wide in CLASSES else "") + "; " + free)
        if own in CLASSES:
            remark.append(f"the pipelines disagree on the class: the second finds class {own}")
    else:
        lost = [word for k, word in (("pairA", "extinction"), ("pairT", "temperature")) if kinds.get(k) == "neither"]
        if lost:
            ambiguous.append("the class fails with a star of the observed colour (" + " and ".join(lost) + " from the colour)")
        if any(kinds.get(k) not in CLASSES for k in ("low", "high") if k in kinds):
            remark.append("the class depends on the extinction")
        if how.both_pipelines and own != kind and own:
            remark.append("the second pipeline finds " + ("no class" if own == "neither" else f"class {own}"))

    # size
    r = m.one("radius", star)
    left = np.sqrt(np.clip(1 - np.array([r.excess_share_J, r.excess_share_K] * 2, float), 0, None))
    radii = r[RADII].values.astype(float) * left * (np.sqrt(0.5) if s.equal_pair else 1)
    notes = m.many("judgements", star)
    notes = notes if how.all_evidence else notes[notes.last_step != True]
    effect = notes.effect if how.both_pipelines or how.size_is_ambiguous else notes.effect_as_written
    large = not_a_dwarf(radii)
    size_text = [f"{radii.min():.1f} to {radii.max():.1f} dwarf radii, limit 2"] if large else [x.text for x, e in zip(notes.itertuples(), notes.effect_as_written) if x.test == "size" and e == "origin"]
    if large and radii.min() * (1 - 2 * r.distance_error) <= MAX_RADIUS and how.size_is_ambiguous:
        ambiguous.append(f"not shown to be a dwarf: {size_text[0]}, and the distance alone is uncertain by {100 * r.distance_error:.0f} per cent")
    elif size_text:
        (ambiguous if how.size_is_ambiguous else origin).append("not a dwarf: " + size_text[0])
    elif not np.isfinite(radii).any():
        pass
    elif np.nanmax(radii) > MAX_RADIUS:
        remark.append(f"{np.nanmin(radii):.1f} to {np.nanmax(radii):.1f} dwarf radii: above the limit of 2 in some versions only")
    if not np.isfinite(radii).all():
        missing.append("radius in some versions" if np.isfinite(radii).any() else "radius")
    if s.equal_pair:
        remark.append("two stars of nearly equal light: the radius is that of one of them")

    # 12 micron
    z = m.one("surplus12", star)
    main = sets[sets["mode"] == "map"]
    written = main.w3_surplus.median() if len(main) else np.nan
    sigma = [largest_sigma(z.first_p), largest_sigma(z.first_p_enlarged), z.second_sigma, z.second_sigma_enlarged]
    text = f"12 micron light above every sum of blackbodies: {ceiling(z.first_p)} and {ceiling(z.first_p_enlarged)} sigma (primary pipeline), {number(sigma[2])} and {number(sigma[3])} (second); residual in units of the error {number(written)} and {number(z.first_unit_enlarged, 3 if abs(z.first_unit_enlarged - 3) < .05 else 1)}, limit 3"
    if not how.significance_12:
        text = f"12 micron light {number(written)} above every sum of blackbodies in units of the error, limit 3"
    if not np.isfinite(sigma).all():
        missing.append("12 micron light in one of its four versions")
    verdict = light_at_12([written, z.first_unit_enlarged], sigma, how.significance_12, how.one_is_enough)
    if verdict == "ambiguous" and not (np.array(sigma) > MAX_12).all():
        text += ": not confirmed"
    put(verdict, text)
    for v in m.many("visir", star).itertuples():
        if v.used and v.first_sigma > MAX_12:
            put(confirmed(True, v.second_sigma > MAX_12, how.both_pipelines), f"flux at {v.wavelength_um:g} micron {v.first_sigma:.1f} sigma above every sum of blackbodies", number(v.second_sigma))
        elif not v.used and v.second_sigma <= MAX_12 and origin:
            remark.append(f"{v.remark}: {v.first_sigma:.1f} and {v.second_sigma:.2f} sigma at {v.wavelength_um:g} micron")

    # bands, lines
    b = m.one("bands", star)
    put(confirmed(band_found(b.sigma329, b.sigma329_without_highest), b.second329_spreads > MAX_BAND, how.both_pipelines), f"hydrocarbon band at 3.29 micron, {number(b.sigma329)} sigma", number(b.second329_spreads))
    if not band_found(b.sigma329, b.sigma329_without_highest):
        if how.both_pipelines and b.second329_sigma > MAX_BAND and b.second329_without_best > MIN_REST:
            ambiguous.append(f"hydrocarbon band at 3.29 micron: {number(b.second329_sigma)} sigma in the second pipeline, {number(b.sigma329)} in the primary one (limit 4): not confirmed")
        elif b.sigma329 > 3:
            remark.append(f"3.29 micron band {b.sigma329:.1f} sigma (limit 4)")
    d353 = b.band353 == b.band353 and not isinstance(b.band353_criteria_missed, str)
    put(confirmed(d353, False, how.both_pipelines), f"band at 3.53 micron, {number(b.sigma353)} sigma", "not measured")
    for x in m.many("lines", star).itertuples():
        if line_found(x.sigma, x.control_limit, x.spreads, x.sigma_without_best):
            put(confirmed(True, x.second_spreads > MIN_LINE and x.second_sigma_without_best > MIN_REST, how.both_pipelines), f"{LINES[x.line]}, {x.spreads:.1f} sigma_c ({x.sigma_without_best:.1f} sigma without its best visit)",
                "not measured" if x.second_spreads != x.second_spreads else f"{x.second_spreads:.1f} sigma_c and {x.second_sigma_without_best:.1f} sigma without its best visit (limits 4 and 3)")
        elif how.one_is_enough and x.second_spreads > MIN_LINE and x.second_sigma_without_best > MIN_REST:
            ambiguous.append(f"{LINES[x.line]}, {x.second_spreads:.1f} sigma_c and {x.second_sigma_without_best:.1f} sigma without its best visit in the second pipeline, {number(x.spreads)} and {number(x.sigma_without_best)} in the primary one (limits 4 and 3): not confirmed")

    if b.sigma329 != b.sigma329:
        missing.append("3.29 micron band")
    elif b.second329_sigma != b.second329_sigma and b.second329_spreads != b.second329_spreads:
        missing.append("3.29 micron band in the second pipeline")
    if b.sigma353 != b.sigma353:
        missing.append("3.53 micron band")
    if not np.isfinite(m.many("lines", star).spreads.astype(float)).any():
        missing.append("infrared lines")

    # H alpha
    h = m.one("h_alpha", star)
    strong = [-h.catalogue_spreads_teff, -h.catalogue_spreads_colour]
    if np.min(strong) > MAX_H_ALPHA:  # both; NaN if one was not measured
        put(confirmed(True, -h.catalogue_spreads_matched > MAX_H_ALPHA, how.both_pipelines), f"H alpha emission in the Gaia catalogue, {strong[0]:.1f} and {strong[1]:.1f} sigma_c", number(-h.catalogue_spreads_matched))
    elif np.nanmax([*strong, -99]) > MAX_H_ALPHA:
        remark.append(f"catalogue H alpha absorption {np.nanmax(strong):.1f} sigma_c weak in one of two comparisons (limit 5 in both)")
    prism = h.prism_spreads > MAX_H_ALPHA and h.prism_stars_as_high == 0 and h.prism_narrow_spreads > MAX_H_ALPHA
    if prism:
        put(confirmed(True, h.second_prism_spreads > MAX_H_ALPHA, how.both_pipelines), f"H alpha emission in the prism spectrum, {h.prism_spreads:.1f} sigma_c", number(h.second_prism_spreads))
    elif how.both_pipelines and h.second_prism_spreads > MAX_H_ALPHA:
        ambiguous.append(f"H alpha emission in the prism spectrum: {number(h.second_prism_spreads)} sigma_c in the second pipeline, {number(h.prism_spreads)} in the primary one (limit 5): not confirmed")
    elif np.nanmax([h.prism_spreads, h.second_prism_spreads, -9]) > 3:
        remark.append(f"prism H alpha {number(h.prism_spreads)} and {number(h.second_prism_spreads)} sigma_c high" + (", but nothing peaks at H alpha itself" if h.prism_spreads > MAX_H_ALPHA else " (limit 5)"))
    if h.calcium_spreads > MAX_H_ALPHA:
        remark.append(f"calcium index {h.calcium_spreads:.1f} sigma_c: active star")
    if not np.isfinite(strong).any():
        missing.append("H alpha in the Gaia catalogue")
    if h.prism_spreads != h.prism_spreads and h.second_prism_spreads != h.second_prism_spreads:
        missing.append("H alpha in the prism spectrum")
    w = m.one("weak_signs", star)
    signs = ["h_alpha", "gas_lines", "band329"]
    p_weak = weak_signs([w[k] for k in signs], [m.control[s.measured, k] for k in signs])
    if how.weak_signs and p_weak < MAX_WEAK_SIGNS:
        ambiguous.append(f"weak signs of gas and hydrocarbons together: H alpha {number(w.h_alpha)}, infrared lines {number(w.gas_lines)}, 3.29 micron {number(w.band329)} sigma_c; chance {p_weak:.1g}, limit 0.001")

    # group, galaxy
    g = m.one("groups", star)
    young = in_group(g.p_together, g.chance, g.membership, g.low_mass, g.height, g.p_height)
    put(confirmed(young, g.second_membership > MIN_MEMBERSHIP and g.second_low_mass >= MIN_LOW_MASS and g.second_height > MIN_HEIGHT, how.both_pipelines),
        f"member of a young group in its own field: {number(g.together, 0)} stars move with it, {number(g.expected)} expected", f"membership {number(g.second_membership, 2)}, low-mass stars {number(g.second_height)} mag high")
    if g.p_together != g.p_together:
        missing.append("group test")
    elif not young and g.p_together < 1e-3:
        remark.append(f"{g.together:.0f} stars move with it where {g.expected:.1f} are expected" + ("; its low-mass stars are raised, but below the limits of the group test" if g.p_height < 0.01 else "; no sign of youth"))
    galaxy_sets = sum(fails(a, p) for a, p in zip(main.galaxy_gain, main.galaxy_p))
    q = m.many("galaxy_second", star)
    speaks = sum(fails(a, p) for a, p in zip(q.gain, q.p))
    better = len(q) > 0 and (q.chi2_galaxy < q.chi2_class).mean() > 0.5
    if kind in CLASSES and main.galaxy_gain.isna().any():
        missing.append("comparison with galaxies")
    elif kind in CLASSES and s.group == "star" and m.one("test_power", star).galaxy != m.one("test_power", star).galaxy:
        missing.append("power of the comparison with galaxies")
    if kind in CLASSES and galaxy_sets >= MIN_SETS:
        ok = better and speaks >= MIN_SHARE_GALAXY * len(q)
        put(confirmed(True, ok, how.both_pipelines), f"a galaxy fits better in {galaxy_sets} of 5 sets", "not measured" if not len(q) else f"{speaks} of {len(q)} versions" + ("" if better else ", where the class model fits better than any galaxy"))
    elif kind in CLASSES and how.both_pipelines and better and speaks >= MIN_SHARE_GALAXY * len(q):
        (ambiguous if how.one_is_enough else remark).append(f"a galaxy fits better in {speaks} of {len(q)} versions of the second pipeline, in {galaxy_sets} of 5 sets of the primary one" + (": not confirmed" if how.one_is_enough else ""))

    # change with time
    v = m.one("light", star)
    if v.orbit_chance < MAX_ORBIT_CHANCE:
        ambiguous.append(f"the infrared light follows the {v.orbit_period:.0f} day Gaia orbit (chance {v.orbit_chance:.1g})")
    if v.p_varies != v.p_varies:
        missing.append("infrared variability")

    # chance alignment
    c = m.one("chance", star)
    known = (c.field_count, c.local_count if how.counts_corrected else c.local_count_first, c.position_u95, c.p_radio if how.counts_corrected else c.p_radio_first)
    expected, product = (chance_product if how.counts_corrected else chance_product_as_first_read)(*known)
    if s.group != "control":
        if product != product:
            ambiguous.append("chance alignment not measured")
        elif product >= MAX_PRODUCT:
            ambiguous.append(f"chance alignment not excluded: product {product:.2f}, limit 0.1 ({expected:.2f} red sources expected)")
        elif product > 0.08:
            remark.append(f"chance product {product:.3f}, just below the limit of 0.1")
        if c.position_u95 != c.position_u95:
            missing.append("position at 12 micron (the largest area was used)")
        if c.p_radio != c.p_radio:
            missing.append("radio flux (no credit given)")
        if product < MAX_PRODUCT <= c.product_high:
            remark.append(f"chance product at most {c.product_high:.2f} (95 per cent), since {counted(c.red_sources_counted)}")
        if product < MAX_PRODUCT <= c.product_wider_count:
            remark.append(f"chance product {c.product_wider_count:.2f} when red sources are counted over a wider area")

    share = star_share_12(s.K, s.W3, s.A0, 0.0 if r.excess_share_K != r.excess_share_K else r.excess_share_K)
    factor = 1.0 if c.position_u95 != c.position_u95 else starlight_factor(share)  # without a position the largest area is used already
    corrected = product * factor
    if product < MAX_PRODUCT <= corrected:
        remark.append(f"chance product {corrected:.2f} if the light of the star at 12 micron is taken into account")

    # findings that are not numbers
    for x, e in zip(notes.itertuples(), effect):
        if x.test == "size" and e in ("size", "origin"):
            continue
        dict(ambiguous=ambiguous, origin=origin, remark=remark)[e].append(x.text)

    status = "natural origin" if origin else "ambiguous" if ambiguous else "unexplained"
    spectrum = "one temperature is enough" if kind == "I" else "several temperatures are needed, and two blackbodies or a smooth distribution describe the light"
    out = dict(star=star, source_id=s.source_id, group=s.group, measured=s.measured, status=status, infrared_class=kind or "not measured", reason="; ".join(origin) if origin else "; ".join(ambiguous) if ambiguous else spectrum + "; no natural origin found",
               also_ambiguous="; ".join(ambiguous) if origin else "", remarks="; ".join(dict.fromkeys(remark)), not_measured="; ".join(missing), not_a_dwarf=bool(size_text), class_second_pipeline=own or "not measured",
               radius_low=np.fmin.reduce(radii), radius_high=np.fmax.reduce(radii), sigma12_first=sigma[0], sigma12_first_enlarged=sigma[1], sigma12_second=sigma[2], sigma12_second_enlarged=sigma[3], unit12=written, unit12_enlarged=z.first_unit_enlarged,
               galaxy_sets=galaxy_sets if kind in CLASSES else np.nan, p_weak_signs=p_weak, red_sources_expected=expected, p_radio=known[3], chance_product=product, chance_product_low=c.product_low, chance_product_high=c.product_high, star_share_12=share, starlight_factor=factor, chance_product_corrected=corrected, p_varies=v.p_varies,
               only_chance_missing=status == "ambiguous" and len(ambiguous) == 1 and ambiguous[0].startswith("chance alignment"))
    out["tests"] = tests(star, m, out, dict(prism=prism or h.second_prism_spreads > MAX_H_ALPHA, catalogue=np.min(strong) > MAX_H_ALPHA, band329=band_found(b.sigma329, b.sigma329_without_highest), band353=d353, young=young or (g.p_together < 1e-3 and g.p_height < 0.01)))
    return out


def tests(star, m, o, found):
    """Tests with their chance to find what they look for, and whether the star passed. Only tests with a chance of 0.8 or more count.

    The chance of the galaxy test was measured with galaxies that are not among the templates of the fit. The status never rests on this table."""
    p, h, b, c = (m.one(t, star) for t in ("test_power", "h_alpha", "bands", "chance"))
    lines = m.many("lines", star)
    lines = lines[lines.line.isin(GAS)]
    margin = lambda x, limit: float(np.clip(1 - max(x, 0) / limit, 0, 1)) if x == x else np.nan
    gas = any(line_found(x.sigma, x.control_limit, x.spreads, x.sigma_without_best) for x in lines.itertuples())
    expected = o["red_sources_expected"] * o["starlight_factor"]
    rows = [("galaxy", p.galaxy if o["infrared_class"] in CLASSES else np.nan, o["galaxy_sets"] < MIN_SETS, margin(o["galaxy_sets"], MIN_SETS)),
            ("chance", np.nan if expected != expected else float(expected < MAX_PRODUCT), o["chance_product_corrected"] < MAX_PRODUCT, margin(o["chance_product_corrected"], MAX_PRODUCT)),
            ("H alpha, catalogue", p.h_alpha_catalogue if h.catalogue_spreads_teff == h.catalogue_spreads_teff else np.nan, not found["catalogue"], margin(-h.catalogue_spreads_teff, MAX_H_ALPHA)), ("H alpha, prism", p.h_alpha_prism, not found["prism"], margin(h.prism_spreads, MAX_H_ALPHA)),
            ("calcium", p.calcium, not h.calcium_spreads > MAX_H_ALPHA, margin(h.calcium_spreads, MAX_H_ALPHA)), ("3.29 micron", p.band329, not found["band329"], margin(b.sigma329, MAX_BAND)),
            ("3.53 micron", p.band353, not found["band353"], margin(b.sigma353, MAX_BAND)), ("gas lines", p.gas_lines, not gas, margin(lines.spreads.max(), MIN_LINE) if len(lines) else np.nan),
            ("young group", m.one("groups", star).power if m.one("groups", star).p_together == m.one("groups", star).p_together else np.nan, not found["young"], np.nan), ("silicate", p.silicate, not o["unit12"] > MAX_12, margin(o["unit12"], MAX_12))]
    return pd.DataFrame(rows, columns=["test", "power", "passed", "margin"]).assign(star=star, counts=lambda d: (d.power >= MIN_POWER) & (d.test != NOT_COUNTED))


def table(m, how=FINAL):
    rows, all_tests = [], []
    for star in m.star["stars"].index:
        o = judge(star, m, how)
        t = o.pop("tests")
        good = t[t.counts & t.passed]
        o |= dict(powerful_tests=int(t.counts.sum()), powerful_tests_passed=len(good), powerful_tests_names=", ".join(good.test), smallest_margin=good.margin.min())
        rows.append(o)
        all_tests.append(t)
    d = pd.DataFrame(rows)
    place = d.status.map({"unexplained": 0, "ambiguous": 1, "natural origin": 2}) + 10 * d.group.map(dict(star=0, dusty=1, control=2))
    d = d.assign(place=place).sort_values(["place", "infrared_class", "powerful_tests_passed", "smallest_margin"], ascending=[True, True, False, False], kind="stable").drop(columns="place")
    return d.reset_index(drop=True), pd.concat(all_tests, ignore_index=True)[["star", "test", "power", "counts", "passed", "margin"]]


STEPS = [("rules as first written, a missing count of red sources read as zero", Readings(False, False, False, False, False)),
         ("red sources counted where the count was missing or old", AS_WRITTEN),
         ("12 micron: true significance in both pipelines", replace(AS_WRITTEN, significance_12=True)),
         ("a natural origin must be found by both pipelines", replace(AS_WRITTEN, significance_12=True, both_pipelines=True)),
         ("weak signs of gas added up", replace(BEFORE_LAST, size_is_ambiguous=False)),
         ("not a dwarf is ambiguous, not a natural origin", BEFORE_LAST)]
LATER = [("stars added later, measured in the same way", BEFORE_LAST),
         ("one version or one pipeline is enough for ambiguous (12 micron, galaxy, lines)", replace(BEFORE_LAST, one_is_enough=True)),
         ("individual judgement on all evidence together", FINAL)]


def steps(m):
    """The outcome after each change of the rules. The steps in LATER include the stars that were measured later."""
    preliminary = pd.read_csv(data("status/preliminary_list.csv"), dtype={"source_id": "int64"})
    names = m.star["stars"].reset_index().set_index("source_id").star
    before = {names.get(i, n) for i, n in zip(preliminary.source_id, preliminary.star)}
    main = m.star["stars"].index[(m.star["stars"].group == "star") & (m.star["stars"].measured == "main")]
    rows = [dict(step="preliminary list, before the vetting with one method", stars=np.nan, unexplained=len(before), ambiguous=np.nan, natural_origin=np.nan, enter="", leave="")]
    everyone = m.star["stars"].index[m.star["stars"].group == "star"]
    for text, how, stars in [*((*s, main) for s in STEPS), *((*s, everyone) for s in LATER)]:
        o = pd.Series({n: judge(n, m, how)["status"] for n in stars})
        now = set(o.index[o == "unexplained"])
        order = lambda x: " ".join(n for n in [*m.star["stars"].index, *sorted(before)] if n in x) if x else ""
        rows.append(dict(step=text, stars=len(o), unexplained=len(now), ambiguous=int((o == "ambiguous").sum()), natural_origin=int((o == "natural origin").sum()), enter=" ".join(dict.fromkeys(order(now - before).split())), leave=" ".join(dict.fromkeys(order(before - now).split()))))
        before = now
    return pd.DataFrame(rows)


def controls(d, m):
    """What the same rules do to stars with known dust and to control stars without an excess. A dusty star that is also in the vetting sample counts in both groups."""
    also = d.star.map(m.star["stars"].also_dusty_control)
    groups = {"known dusty stars": d[(d.group == "dusty") | also], "control stars": d[d.group == "control"], "unexplained stars": d[(d.group == "star") & (d.status == "unexplained")]}
    tests_ = {"one temperature fails": lambda x: x.infrared_class.isin(["II", "neither"]), "unclassified": lambda x: x.infrared_class == "neither",
              "12 micron residual above 3 in units of the error": lambda x: x.unit12 > MAX_12, "12 micron light above 3 sigma, both pipelines, both error treatments": lambda x: (x[[c for c in x if c.startswith("sigma12")]] > MAX_12).all(axis=1),
              "12 micron light above 3 sigma in at least one of these versions": lambda x: (x[[c for c in x if c.startswith("sigma12")]] > MAX_12).any(axis=1),
              "a galaxy fits better": lambda x: x.galaxy_sets >= MIN_SETS, "weak signs of gas together below 0.001": lambda x: x.p_weak_signs < MAX_WEAK_SIGNS, "not a dwarf": lambda x: x.not_a_dwarf,
              "infrared varies (p < 0.01)": lambda x: x.p_varies < 0.01,
              "status natural origin": lambda x: x.status == "natural origin", "status ambiguous": lambda x: x.status == "ambiguous", "status ambiguous only because of the chance alignment": lambda x: x.only_chance_missing, "status unexplained": lambda x: x.status == "unexplained"}
    return pd.DataFrame([dict(test=t) | {k: v for g, x in groups.items() for k, v in ((g, int(f(x).sum())), (g + ", number", len(x)))} for t, f in tests_.items()])


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    m = Measurements()
    final, power = table(m)
    first, _ = table(m, AS_WRITTEN)
    final.to_csv(results("status.csv"), index=False)
    first.to_csv(results("status_as_written.csv"), index=False)
    power.to_csv(results("status_tests.csv"), index=False)
    change = steps(m)
    change.to_csv(results("status_steps.csv"), index=False)
    c = controls(final, m)
    c.to_csv(results("status_controls.csv"), index=False)
    stars = final[final.group == "star"]
    for word, part in stars.groupby("status", sort=False):
        print(f"\n{word}: {len(part)}")
        for r in part.itertuples():
            print(f"  {r.star:8s} class {r.infrared_class:8s} {r.reason}")
    print("\n" + change.to_string(index=False), "\n\n" + c.to_string(index=False))


if __name__ == "__main__":
    main()
