"""Every rule of dysonatlas.status, tried one at a time: a clean star gets one changed measurement, and the status must follow."""
import numpy as np
import pandas as pd
import pytest

from dysonatlas import status
from dysonatlas.config import DATA
from dysonatlas.status import AS_WRITTEN, BEFORE_LAST, FINAL, Measurements, chance_product, chance_product_as_first_read, class_of, class_second, confirmed, in_group, judge, light_at_12, not_a_dwarf, weak_signs

archive = pytest.mark.skipif(not (DATA / "status").exists(), reason="data folder not found")


def sets(gain=1.0, p=0.5, p_two=0.5, p_smooth=0.5, failed=5):
    n = 5 - failed
    return pd.DataFrame(dict(gain=[gain] * failed + [0.0] * n, p=[p] * failed + [1.0] * n, p_two=p_two, p_smooth=p_smooth))


# ---- single rules
def test_three_of_five_sets_decide_about_one_temperature():
    assert class_of(sets()) == "I"
    assert class_of(sets(20, 0.001, failed=2)) == "I"
    assert class_of(sets(20, 0.001, failed=3)) == "II"
    assert class_of(sets(20, 0.02)) == "I" and class_of(sets(8.9, 0.001)) == "I"  # both limits must be passed


def test_two_bodies_or_a_smooth_distribution_must_describe_class_two():
    assert class_of(sets(20, 0.001, 0.001, 0.02)) == "II"
    assert class_of(sets(20, 0.001, 0.02, 0.001)) == "II"
    assert class_of(sets(20, 0.001, 0.001, 0.001)) == "neither"
    assert class_of(sets(20, 0.001, np.nan, np.nan)) == "neither"  # not measured is not passed
    assert class_of(sets().iloc[:0]) is None


def test_the_second_pipeline_has_one_set():
    assert [class_second(8, 0.001, 0.5), class_second(20, 0.001, 0.5), class_second(20, 0.001, 0.001), class_second(20, 0.001, np.nan)] == ["I", "II", "neither", "neither"]


@pytest.mark.parametrize("units, sigmas, now, first", [
    ((5, 5), (3.4, 3.4, 5, 5), "origin", "origin"),
    ((2.8, 2.8), (3.4, 3.4, 5, 5), "ambiguous", ""),        # significant in all four versions, the written unit is not
    ((5, 2.9), (3.4, 3.4, 5, 5), "ambiguous", "origin"),
    ((5, 5), (3.4, 3.4, 5, 2.9), "ambiguous", "origin"),     # one version does not confirm it
    ((5, 5), (3.4, 3.4, 5, np.nan), "ambiguous", "origin"),  # one version was not measured
    ((1, 1), (1, 1, 3.1, 1), "ambiguous", ""), ((1, 1), (np.nan, np.nan, 1, 3.1), "ambiguous", ""),  # one version is enough
    ((1, 1), (2.9, 1, 1, 1), "high", ""), ((1, 1), (np.nan,) * 4, "", ""),
    ((1, 1), (2.6, 1, 1, 1), "high", ""), ((1, 1), (1, 1, 1, 1), "", "")])
def test_light_at_12_micron(units, sigmas, now, first):
    assert light_at_12(units, sigmas) == now
    assert light_at_12(units, sigmas, significance=False) == first


def test_one_version_at_12_micron_was_only_a_remark_before():
    assert light_at_12((1, 1), (1, 1, 3.1, 1), one_is_enough=False) == "high"
    assert light_at_12((2.8, 2.8), (3.4, 3.4, 5, 5), one_is_enough=False) == "ambiguous"
    assert light_at_12((5, 5), (3.4, 3.4, 5, 5), one_is_enough=False) == "origin"


def test_a_natural_origin_needs_both_pipelines():
    assert [confirmed(True, True), confirmed(True, False), confirmed(False, True), confirmed(True, False, both=False)] == ["origin", "ambiguous", "", "origin"]


def test_a_radius_counts_only_in_all_four_versions():
    assert not_a_dwarf([2.1, 2.2, 2.3, 2.4])
    assert not not_a_dwarf([1.9, 2.2, 2.3, 2.4])
    assert not not_a_dwarf([2.1, 2.2, 2.3, np.nan])


def test_every_criterion_of_the_group_test_is_needed():
    good = dict(p_together=1e-5, chance=0.001, membership=0.95, low_mass=6, height=1.5, p_height=0.001)
    assert in_group(**good)
    for name, value in dict(p_together=0.01, chance=0.02, membership=0.8, low_mass=4, height=0.9, p_height=0.02).items():
        assert not in_group(**{**good, name: value}) and not in_group(**{**good, name: np.nan}), name


def test_chance_alignments():
    expected, product = chance_product(0.1, 0.4, 0.5, 0.5)
    assert (expected, product) == (0.4, 0.2)  # the larger count, times the radio factor
    assert chance_product(0.1, 0.4, 0.25, 0.5)[0] == pytest.approx(0.1)  # a circle of half the radius
    assert chance_product(0.1, 0.4, 3.0, 1.0)[0] == pytest.approx(1.6)  # never more than one arcsec
    assert chance_product(0.1, 0.4, 0.5, 0.0)[1] == pytest.approx(0.4 / 260)  # the radio factor has a floor


def test_a_missing_value_is_never_zero_and_never_a_pass():
    nan = np.nan
    assert all(np.isnan(x) for x in chance_product(0.0, nan, 0.5, 0.5))
    assert all(np.isnan(x) for x in chance_product(nan, nan, 0.5, 0.5))
    assert chance_product(0.5, nan, 0.5, 0.5)[1] == 0.25  # one count alone can show that a chance alignment is possible
    assert chance_product(0.1, 0.4, 0.5, nan)[1] == 0.4  # no radio flux, no credit
    assert chance_product(0.1, 0.4, nan, 1.0)[0] == pytest.approx(1.6)  # no position, largest area
    assert chance_product_as_first_read(0.0, nan, 0.5, 0.5) == (0.0, 0.0)  # what the correction changed
    assert np.isnan(weak_signs([nan, nan], [np.arange(10.0)] * 2))


def test_a_set_without_a_value_is_no_pass():
    """Two failures and one missing set could be three failures."""
    s = sets(20, 0.001, failed=2)
    s.loc[4, ["gain", "p"]] = np.nan
    assert class_of(s) is None
    s = sets(20, 0.001, failed=1)
    s.loc[4, "gain"] = np.nan
    assert class_of(s) == "I"
    s = sets(20, 0.001, failed=3)
    s.loc[4, "p"] = np.nan
    assert class_of(s) == "II"
    assert class_second(np.nan, 0.5, 0.5) is None and class_second(20, np.nan, 0.5) is None


def test_starlight_pulls_the_centre_of_light_to_the_star():
    share, true = 0.3, 0.4  # a source 0.4 arcsec from the star gives 70 per cent of the light
    centre = share * 0 + (1 - share) * true
    assert centre**2 * status.starlight_factor(share) == pytest.approx(true**2)
    assert status.starlight_factor(0.0) == 1
    assert np.isnan(status.starlight_factor(1.2)) and np.isnan(status.starlight_factor(np.nan))
    assert status.star_share_12(10.05, 10.0, 0, 0) == pytest.approx(1)  # a normal dwarf without an excess
    assert status.star_share_12(10.05, 7.5, 0, 0) == pytest.approx(0.1)
    assert status.star_share_12(10.05, 7.5, 0, 0.5) == pytest.approx(0.05)
    assert status.star_share_12(10.05, 7.5, 25, 0) == pytest.approx(0.1 * 10**0.4)


def test_weak_signs_are_added_up():
    control = np.linspace(-3, 3, 999)
    assert weak_signs([5, 5, 5], [control] * 3) < 1e-3 < weak_signs([0, 0, 0], [control] * 3)
    assert weak_signs([5, np.nan, 5], [control] * 3) == weak_signs([5, 5], [control] * 2)


# ---- a whole star
@pytest.fixture(scope="module")
def measured():
    if not (DATA / "status").exists():
        pytest.skip("data folder not found")
    m = Measurements()
    out = {n: judge(n, m) for n in m.star["stars"].index[m.star["stars"].group == "star"]}
    clean = [n for n, o in out.items() if o["status"] == "unexplained" and not o["remarks"] and not o["not_measured"]]
    return m, {k: next(n for n in clean if out[n]["infrared_class"] == k) for k in ("I", "II")}


def changed(m, star, **tables):
    """The same measurements with new values for one star. A list of rows replaces all rows of the star."""
    t = {n: d.copy() for n, d in m.t.items()}
    for name, new in tables.items():
        d = t[name]
        if isinstance(new, list):
            t[name] = pd.concat([d[d.star != star], pd.DataFrame([dict(star=star) | r for r in new])], ignore_index=True)
        else:
            for column, value in new.items():
                assert column in d, column
                d[column] = d[column].astype(object) if isinstance(value, (str, bool)) or d[column].dtype.kind not in 'fi' else d[column].astype(float)
                d.loc[d.star == star, column] = value
    return Measurements(t)


HIGH = dict(first_unit=5.0, first_unit_enlarged=5.0, first_p=1e-4, first_p_enlarged=1e-4, second_sigma=5.0, second_sigma_enlarged=5.0)
YOUNG = dict(p_together=1e-5, chance=0.001, membership=0.95, low_mass=6, height=1.5, p_height=0.001, second_membership=0.95, second_low_mass=6, second_height=1.5)
LINE = dict(line="Bra", sigma=6.0, control_limit=3.0, spreads=6.0, sigma_without_best=4.0, second_spreads=5.0, second_sigma_without_best=4.0)
CASES = [  # changed tables, status by the final rules, status by the rules as first written
    ("nothing", {}, "unexplained", "unexplained"),
    ("unclassified", dict(class_sets=dict(gain=99.0, p=0.0001, p_two=0.0001, p_smooth=0.0001)), "ambiguous", "ambiguous"),
    ("12 micron", dict(surplus12=HIGH, class_sets=dict(w3_surplus=5.0)), "natural origin", "natural origin"),
    ("12 micron, second pipeline silent", dict(surplus12=HIGH | dict(second_sigma=1.0), class_sets=dict(w3_surplus=5.0)), "ambiguous", "natural origin"),
    ("12 micron, one version of the second pipeline", dict(surplus12=dict(second_sigma=3.1)), "ambiguous", "unexplained"),
    ("12 micron, one version of the primary pipeline", dict(surplus12=dict(first_p_enlarged=0.001)), "ambiguous", "unexplained"),
    ("12 micron, just below in every version", dict(surplus12=dict(first_p=0.0015, first_p_enlarged=0.0015, second_sigma=2.9, second_sigma_enlarged=2.9)), "unexplained", "unexplained"),
    ("3.29 micron", dict(bands=dict(sigma329=9.0, sigma329_without_highest=8.0, second329_spreads=7.0)), "natural origin", "natural origin"),
    ("3.29 micron, one visit makes it", dict(bands=dict(sigma329=3.9, sigma329_without_highest=2.0, second329_spreads=7.0, second329_sigma=3.0)), "unexplained", "unexplained"),
    ("3.29 micron, primary pipeline only", dict(bands=dict(sigma329=9.0, sigma329_without_highest=8.0, second329_spreads=2.0)), "ambiguous", "natural origin"),
    ("3.29 micron, second pipeline only", dict(bands=dict(second329_sigma=5.0, second329_without_best=4.0)), "ambiguous", "unexplained"),
    ("hydrogen line", dict(lines=[LINE]), "natural origin", "natural origin"),
    ("hydrogen line, primary pipeline only", dict(lines=[LINE | dict(second_spreads=3.0)]), "ambiguous", "natural origin"),
    ("hydrogen line, second pipeline only", dict(lines=[LINE | dict(sigma=1.0, spreads=1.0, sigma_without_best=0.5)]), "ambiguous", "unexplained"),
    ("hydrogen line, second pipeline only, one visit makes it", dict(lines=[LINE | dict(sigma=1.0, spreads=1.0, sigma_without_best=0.5, second_sigma_without_best=2.7)]), "unexplained", "unexplained"),
    ("H alpha, catalogue", dict(h_alpha=dict(catalogue_spreads_teff=-7.0, catalogue_spreads_colour=-6.0, catalogue_spreads_matched=-6.0)), "natural origin", "natural origin"),
    ("H alpha, one comparison only", dict(h_alpha=dict(catalogue_spreads_teff=-7.0, catalogue_spreads_colour=-4.0)), "unexplained", "unexplained"),
    ("H alpha, prism", dict(h_alpha=dict(prism_spreads=8.0, prism_stars_as_high=0, prism_narrow_spreads=7.0, second_prism_spreads=7.0)), "natural origin", "natural origin"),
    ("H alpha, prism, primary pipeline only", dict(h_alpha=dict(prism_spreads=8.0, prism_stars_as_high=0, prism_narrow_spreads=7.0, second_prism_spreads=2.0)), "ambiguous", "natural origin"),
    ("weak signs together", dict(weak_signs=dict(h_alpha=30.0, gas_lines=30.0, band329=30.0)), "ambiguous", "unexplained"),
    ("young group", dict(groups=YOUNG), "natural origin", "natural origin"),
    ("young group, second pipeline silent", dict(groups=YOUNG | dict(second_membership=0.3)), "ambiguous", "natural origin"),
    ("large star", dict(radius=dict(R_J=3.0, R_K=3.0, R_J_colour=3.0, R_K_colour=3.0, excess_share_J=0.0, excess_share_K=0.0)), "ambiguous", "natural origin"),
    ("galaxy", dict(class_sets=dict(galaxy_gain=30.0, galaxy_p=0.0001), galaxy_second=[dict(gain=30.0, p=0.0001, chi2_galaxy=10.0, chi2_class=40.0)] * 5), "natural origin", "natural origin"),
    ("galaxy, second pipeline silent", dict(class_sets=dict(galaxy_gain=30.0, galaxy_p=0.0001), galaxy_second=[dict(gain=1.0, p=0.5, chi2_galaxy=40.0, chi2_class=10.0)] * 5), "ambiguous", "natural origin"),
    ("galaxy, second pipeline only", dict(class_sets=dict(galaxy_gain=1.0, galaxy_p=0.5), galaxy_second=[dict(gain=30.0, p=0.0001, chi2_galaxy=10.0, chi2_class=40.0)] * 5), "ambiguous", "unexplained"),
    ("light follows an orbit", dict(light=dict(orbit_period=90.0, orbit_chance=0.001)), "ambiguous", "ambiguous"),
    ("galaxy better in the second pipeline too, but the class model fits best", dict(class_sets=dict(galaxy_gain=30.0, galaxy_p=0.0001), galaxy_second=[dict(gain=30.0, p=0.0001, chi2_galaxy=40.0, chi2_class=10.0)] * 5), "ambiguous", "natural origin"),
    ("3.29 micron, strong, but one visit makes it", dict(bands=dict(sigma329=9.0, sigma329_without_highest=2.0, second329_spreads=7.0, second329_sigma=3.0)), "unexplained", "unexplained"),
    ("hydrogen line, one visit makes it", dict(lines=[LINE | dict(sigma_without_best=2.0, second_spreads=1.0)]), "unexplained", "unexplained"),
    ("hydrogen line, one visit makes it, but the second pipeline finds it", dict(lines=[LINE | dict(sigma_without_best=2.0)]), "ambiguous", "unexplained"),
    ("H alpha, prism, nothing peaks at the line", dict(h_alpha=dict(prism_spreads=8.0, prism_stars_as_high=0, prism_narrow_spreads=2.0, second_prism_spreads=2.0)), "unexplained", "unexplained"),
    ("H alpha, prism, control stars as high", dict(h_alpha=dict(prism_spreads=8.0, prism_stars_as_high=3, prism_narrow_spreads=7.0, second_prism_spreads=2.0)), "unexplained", "unexplained"),
    ("a natural origin and an ambiguous point", dict(lines=[LINE], chance=dict(local_count=5.0, local_count_first=5.0, p_radio=1.0, p_radio_first=1.0, position_u95=0.5)), "natural origin", "natural origin"),
    ("product just above the limit", dict(chance=dict(field_count=0.0, local_count=0.101, local_count_first=0.101, p_radio=1.0, p_radio_first=1.0, position_u95=0.5)), "ambiguous", "ambiguous"),
    ("product just below the limit", dict(chance=dict(field_count=0.0, local_count=0.099, local_count_first=0.099, p_radio=1.0, p_radio_first=1.0, position_u95=0.5)), "unexplained", "unexplained"),
    ("many red sources", dict(chance=dict(local_count=5.0, local_count_first=5.0, p_radio=1.0, p_radio_first=1.0, position_u95=0.5)), "ambiguous", "ambiguous"),
    ("red sources not counted", dict(chance=dict(local_count=np.nan, field_count=0.0)), "ambiguous", "ambiguous"),
    ("spectrum not measured", dict(class_sets=[]), "ambiguous", "ambiguous"),
    # each limit from both sides
    ("H alpha, catalogue, just above", dict(h_alpha=dict(catalogue_spreads_teff=-5.3, catalogue_spreads_colour=-5.3, catalogue_spreads_matched=-5.3)), "natural origin", "natural origin"),
    ("H alpha, catalogue, just below", dict(h_alpha=dict(catalogue_spreads_teff=-4.7, catalogue_spreads_colour=-4.7, catalogue_spreads_matched=-5.3)), "unexplained", "unexplained"),
    ("H alpha, catalogue, matched stars just below", dict(h_alpha=dict(catalogue_spreads_teff=-5.3, catalogue_spreads_colour=-5.3, catalogue_spreads_matched=-4.7)), "ambiguous", "natural origin"),
    ("H alpha, catalogue, no value for one comparison", dict(h_alpha=dict(catalogue_spreads_teff=-7.0, catalogue_spreads_colour=np.nan, catalogue_spreads_matched=-7.0)), "unexplained", "unexplained"),
    ("H alpha, prism, second pipeline only", dict(h_alpha=dict(prism_spreads=1.0, second_prism_spreads=5.3)), "ambiguous", "unexplained"),
    ("H alpha, prism, second pipeline just below", dict(h_alpha=dict(prism_spreads=1.0, second_prism_spreads=4.7)), "unexplained", "unexplained"),
    ("3.29 micron, just above", dict(bands=dict(sigma329=4.3, sigma329_without_highest=4.3, second329_spreads=4.3)), "natural origin", "natural origin"),
    ("3.29 micron, just below", dict(bands=dict(sigma329=3.7, sigma329_without_highest=3.7, second329_spreads=3.7, second329_sigma=3.7)), "unexplained", "unexplained"),
    ("3.29 micron, one visit makes it in the second pipeline", dict(bands=dict(second329_sigma=5.0, second329_without_best=2.7)), "unexplained", "unexplained"),
    ("3.53 micron", dict(bands=dict(band353=5.0, sigma353=9.0, band353_criteria_missed=np.nan)), "ambiguous", "natural origin"),
    ("hydrogen line, just above", dict(lines=[LINE | dict(spreads=4.3, sigma_without_best=3.3, second_spreads=4.3, second_sigma_without_best=3.3)]), "natural origin", "natural origin"),
    ("hydrogen line, too few sigma_c", dict(lines=[LINE | dict(spreads=3.7, second_spreads=1.0)]), "unexplained", "unexplained"),
    ("hydrogen line, too few sigma_c, but the second pipeline finds it", dict(lines=[LINE | dict(spreads=3.7)]), "ambiguous", "unexplained"),
    ("hydrogen line, one visit almost makes it", dict(lines=[LINE | dict(sigma_without_best=2.7, second_spreads=1.0)]), "unexplained", "unexplained"),
    ("hydrogen line, one visit almost makes it, but the second pipeline finds it", dict(lines=[LINE | dict(sigma_without_best=2.7)]), "ambiguous", "unexplained"),
    ("hydrogen line, as high in control stars", dict(lines=[LINE | dict(control_limit=7.0, second_spreads=1.0)]), "unexplained", "unexplained"),
    ("hydrogen line, as high in control stars, but the second pipeline finds it", dict(lines=[LINE | dict(control_limit=7.0)]), "ambiguous", "unexplained"),
    ("hydrogen line, one visit makes it in the second pipeline", dict(lines=[LINE | dict(second_sigma_without_best=2.7)]), "ambiguous", "natural origin"),
    ("young group, just above", dict(groups=YOUNG | dict(membership=0.92, low_mass=5, height=1.05, second_membership=0.92, second_low_mass=5, second_height=1.05)), "natural origin", "natural origin"),
    ("young group, second membership just below", dict(groups=YOUNG | dict(second_membership=0.88)), "ambiguous", "natural origin"),
    ("young group, too few low-mass stars in the second pipeline", dict(groups=YOUNG | dict(second_low_mass=4)), "ambiguous", "natural origin"),
    ("young group, low-mass stars not high enough in the second pipeline", dict(groups=YOUNG | dict(second_height=0.95)), "ambiguous", "natural origin"),
    ("galaxy, three of five versions", dict(class_sets=dict(galaxy_gain=30.0, galaxy_p=0.0001), galaxy_second=[dict(gain=g, p=0.0001, chi2_galaxy=10.0, chi2_class=40.0) for g in (30.0, 30.0, 30.0, 1.0, 1.0)]), "natural origin", "natural origin"),
    ("galaxy, two of five versions", dict(class_sets=dict(galaxy_gain=30.0, galaxy_p=0.0001), galaxy_second=[dict(gain=g, p=0.0001, chi2_galaxy=10.0, chi2_class=40.0) for g in (30.0, 30.0, 1.0, 1.0, 1.0)]), "ambiguous", "natural origin"),
    ("large without the light of the excess", dict(radius=dict(R_J=2.5, R_K=2.5, R_J_colour=2.5, R_K_colour=2.5, excess_share_J=0.3, excess_share_K=0.3, distance_error=0.0)), "ambiguous", "natural origin"),
    ("large only with the light of the excess", dict(radius=dict(R_J=2.2, R_K=2.2, R_J_colour=2.2, R_K_colour=2.2, excess_share_J=0.3, excess_share_K=0.3, distance_error=0.0)), "unexplained", "unexplained"),
    ("orbit, too likely by chance", dict(light=dict(orbit_period=90.0, orbit_chance=0.02)), "unexplained", "unexplained"),
    ("no position: the largest area", dict(chance=dict(field_count=0.0, local_count=0.03, local_count_first=0.03, p_radio=1.0, p_radio_first=1.0, position_u95=np.nan)), "ambiguous", "ambiguous"),
]


@archive
@pytest.mark.parametrize("name, tables, final, first", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("kind", ["I", "II"])
def test_one_measurement_decides(measured, kind, name, tables, final, first):
    m, clean = measured
    star = clean[kind]
    new = changed(m, star, **tables)
    now = judge(star, new, FINAL)
    assert now["status"] == final, now["reason"]
    assert judge(star, new, AS_WRITTEN)["status"] == first
    if final != "unexplained":
        assert now["reason"]


def modes(m, star, **new):
    """All rows of the class table of one star, with new values for single versions of the measurement."""
    d = m.t["class_sets"]
    d = d[d.star == star].copy()
    for mode, values in new.items():
        if not (d["mode"] == mode).any():  # the pairs exist only where the colour of the star asks for them
            d = pd.concat([d, d[d["mode"] == "map"].assign(mode=mode)], ignore_index=True)
        for column, value in values.items():
            d[column] = d[column].astype(float)
            d.loc[d["mode"] == mode, column] = value
    return d.drop(columns="star").to_dict("records")


FAILED = dict(gain=99.0, p=0.0001, p_two=0.0001, p_smooth=0.0001)


@archive
@pytest.mark.parametrize("kind", ["I", "II"])
def test_the_class_must_hold_with_a_star_of_the_observed_colour(measured, kind):
    """The class itself comes from the errors of the catalogue. The enlarged errors and other extinctions are only named."""
    m, clean = measured
    star = clean[kind]
    for mode, final in (("pairA", "ambiguous"), ("pairT", "ambiguous"), ("wide", "unexplained"), ("map", "ambiguous")):
        o = judge(star, changed(m, star, class_sets=modes(m, star, **{mode: FAILED})))
        assert o["status"] == final, mode
        assert o["infrared_class"] == ("neither" if mode == "map" else kind)


@archive
def test_the_12_micron_unit_is_the_median_of_the_five_sets(measured):
    m, clean = measured
    star = clean["I"]
    rows = modes(m, star)
    place = [i for i, r in enumerate(rows) if r["mode"] == "map"]
    assert len(place) == 5
    for low, final in ((2, "natural origin"), (3, "ambiguous")):
        for n, i in enumerate(place):
            rows[i]["w3_surplus"] = 1.0 if n < low else 5.0
        o = judge(star, changed(m, star, class_sets=rows, surplus12=HIGH))
        assert o["status"] == final and o["unit12"] == (5.0 if low == 2 else 1.0)


@archive
def test_the_limit_of_the_weak_signs_is_one_in_a_thousand(measured):
    m, clean = measured
    star = clean["I"]
    signs = ["h_alpha", "gas_lines", "band329"]
    control = [m.control[m.star["stars"].measured[star], k] for k in signs]
    tried = {}
    for share in np.geomspace(0.5, 0.005, 200):
        values = [float(np.quantile(o, 1 - share)) for o in control]
        tried[weak_signs(values, control)] = values
    for low, high, final in ((3e-4, 9e-4, "ambiguous"), (1.1e-3, 6e-3, "unexplained")):
        p, values = next((p, v) for p, v in tried.items() if low < p < high)
        o = judge(star, changed(m, star, weak_signs=dict(zip(signs, values))))
        assert o["status"] == final and o["p_weak_signs"] == pytest.approx(p)


@archive
def test_each_star_is_compared_with_control_stars_measured_in_the_same_way(measured):
    m, clean = measured
    star = clean["I"]
    kinds = sorted({k for k, _ in m.control})
    assert len(kinds) == 2
    values = dict(h_alpha=1.0, gas_lines=1.0, band329=1.0)
    p = [judge(star, changed(m, star, stars=dict(measured=k), weak_signs=values))["p_weak_signs"] for k in kinds]
    assert p == pytest.approx([weak_signs(values.values(), [m.control[k, s] for s in values]) for k in kinds]) and p[0] != p[1]


@archive
def test_a_flux_near_10_micron_that_is_not_used_decides_nothing(measured):
    m, clean = measured
    row = dict(wavelength_um=10.7, flux_mjy=10.0, first_sigma=9.0, second_sigma=9.0, used=False, remark="calibration uncertain")
    assert judge(clean["I"], changed(m, clean["I"], visir=[row]))["status"] == "unexplained"


@archive
def test_hand_written_findings_have_the_effect_that_the_table_gives(measured):
    m, clean = measured
    star = clean["I"]
    for effect, final in (("ambiguous", "ambiguous"), ("origin", "natural origin"), ("remark", "unexplained")):
        o = judge(star, changed(m, star, judgements=[dict(test="published list", effect=effect, effect_as_written="remark", text="a finding")]))
        assert o["status"] == final and "a finding" in o["reason"] + o["remarks"]


@archive
def test_the_last_judgements_do_not_change_the_earlier_steps(measured):
    m, clean = measured
    row = dict(test="youth", effect="ambiguous", effect_as_written="remark", last_step=True, text="many weak signs")
    new = changed(m, clean["I"], judgements=[row])
    assert judge(clean["I"], new)["status"] == "ambiguous"
    assert [judge(clean["I"], new, how)["status"] for how in (BEFORE_LAST, AS_WRITTEN)] == ["unexplained"] * 2


@archive
def test_only_passed_tests_with_enough_power_are_counted(measured):
    """A star that fails a powerful test is not credited with it."""
    m, clean = measured
    t = changed(m, clean["I"], test_power=dict(galaxy=0.99), class_sets=dict(galaxy_gain=30.0, galaxy_p=0.0001)).t
    small = Measurements({n: d if n == "control_signs" else d[d.star == clean["I"]] for n, d in t.items()})
    row = status.table(small)
    row = (row[0] if isinstance(row, tuple) else row).iloc[0]
    assert row.powerful_tests == row.powerful_tests_passed + 1 and "galaxy" not in row.powerful_tests_names.split(", ")


@archive
def test_a_flux_near_10_micron_needs_both_pipelines(measured):
    m, clean = measured
    row = dict(wavelength_um=10.7, flux_mjy=10.0, first_sigma=4.0, second_sigma=4.0, used=True, remark="")
    for second, final in ((4.0, "natural origin"), (1.0, "ambiguous"), (np.nan, "ambiguous")):
        assert judge(clean["I"], changed(m, clean["I"], visir=[row | dict(second_sigma=second)]))["status"] == final


@archive
def test_missing_measurements_are_named(measured):
    m, clean = measured
    for table, column, word in (("groups", "p_together", "group"), ("bands", "sigma329", "3.29"), ("radius", "R_J", "radius"), ("light", "p_varies", "infrared variability"), ("surplus12", "second_sigma", "12 micron"),
                                ("chance", "position_u95", "position"), ("chance", "p_radio", "radio"), ("class_sets", "galaxy_gain", "galax")):
        assert word in judge(clean["I"], changed(m, clean["I"], **{table: {column: np.nan}}))["not_measured"], table


@archive
def test_which_tests_count(measured):
    """Only a passed test that could have found its signature counts, the 3.53 micron band never, and a missing value never."""
    m, clean = measured
    count = lambda **tables: judge(clean["I"], changed(m, clean["I"], **tables))["tests"].set_index("test").counts
    assert count(test_power=dict(galaxy=0.8))["galaxy"] and not count(test_power=dict(galaxy=0.79))["galaxy"] and not count(test_power=dict(galaxy=np.nan))["galaxy"]
    assert not count(test_power=dict(band353=1.0))["3.53 micron"]
    assert count(test_power=dict(h_alpha_catalogue=0.9))["H alpha, catalogue"]
    assert not count(test_power=dict(h_alpha_catalogue=0.9), h_alpha=dict(catalogue_spreads_teff=np.nan))["H alpha, catalogue"]
    assert not count(groups=dict(p_together=np.nan, power=1.0))["young group"]
    assert not judge(clean["I"], changed(m, clean["I"], lines=[LINE]))["tests"].set_index("test").passed["gas lines"]


@archive
def test_a_radius_near_the_limit_is_called_so(measured):
    """The star is ambiguous either way; with an uncertain distance the text does not say that it is no dwarf."""
    m, clean = measured
    large = dict(R_J=2.2, R_K=2.2, R_J_colour=2.2, R_K_colour=2.2, excess_share_J=0.0, excess_share_K=0.0)
    for error, text in ((0.01, "not a dwarf"), (0.14, "not shown to be a dwarf")):
        o = judge(clean["I"], changed(m, clean["I"], radius=large | dict(distance_error=error)))
        assert o["status"] == "ambiguous" and o["reason"].startswith(text)
    o = judge(clean["I"], changed(m, clean["I"], radius={k: np.nan for k in status.RADII}))
    assert "radius" in o["not_measured"].split("; ") and np.isnan(o["radius_low"])


@archive
def test_the_two_pipelines_can_disagree_on_a_star_without_class(measured):
    m, clean = measured
    o = judge(clean["II"], changed(m, clean["II"], class_sets=dict(gain=99.0, p=0.0001, p_two=0.0001, p_smooth=0.0001)))
    assert o["status"] == "ambiguous" and "disagree on the class: the second finds class II" in o["remarks"]


@archive
def test_a_star_is_added_by_rows_only(measured):
    m, clean = measured
    t = {n: d if n == "control_signs" else pd.concat([d, d[d.star == clean["II"]].assign(star="new")], ignore_index=True) for n, d in m.t.items()}
    out = judge("new", Measurements(t))
    assert out["status"] == "unexplained" and out["infrared_class"] == "II"
    with pytest.raises(ValueError, match="more than one row"):
        Measurements({n: pd.concat([d, d]) if n == "radius" else d for n, d in t.items()})


@archive
def test_the_outcome_is_the_published_one(measured):
    published = DATA / "published/status.csv"
    if not published.exists():
        pytest.skip("no published numbers")
    old, m = pd.read_csv(published).set_index("star"), measured[0]
    now = {n: judge(n, m) for n in m.star["stars"].index}
    assert set(now) == set(old.index)
    assert all(now[n]["status"] == old.status[n] and now[n]["infrared_class"] == old.infrared_class[n] for n in now)


@archive
def test_the_correction_for_starlight_decides_nothing(measured):
    m, clean = measured
    near = dict(field_count=0.0, local_count=0.099, local_count_first=0.099, p_radio=1.0, p_radio_first=1.0, position_u95=0.5)
    o = judge(clean["I"], changed(m, clean["I"], chance=near, stars=dict(K=10.0, W3=9.0)))
    assert o["status"] == "unexplained" and o["chance_product_corrected"] > 0.1 and "light of the star" in o["remarks"]


@archive
def test_a_pair_of_equal_stars_has_the_radius_of_one(measured):
    m, clean = measured
    table = dict(radius=dict(R_J=2.4, R_K=2.4, R_J_colour=2.4, R_K_colour=2.4, excess_share_J=0.0, excess_share_K=0.0))
    assert judge(clean["I"], changed(m, clean["I"], **table))["status"] == "ambiguous"
    o = judge(clean["I"], changed(m, clean["I"], stars=dict(equal_pair=True), **table))
    assert o["status"] == "unexplained" and o["radius_high"] == pytest.approx(2.4 / 2**0.5)


@archive
def test_the_first_reading_differs_only_through_the_readings(measured):
    """With the readings switched on one by one the sample moves from the first to the final one without another step."""
    m = measured[0]
    d = status.steps(m)
    assert list(d.step[1:]) == [s[0] for s in [*status.STEPS, *status.LATER]] and status.LATER[-1][1] == FINAL
    assert d.unexplained.iloc[-1] == sum(judge(n, m)["status"] == "unexplained" for n in m.star["stars"].index[m.star["stars"].group == "star"])
    for before, after in zip(d.itertuples(), d.iloc[1:].itertuples()):
        assert after.unexplained - before.unexplained == len(after.enter.split()) - len(after.leave.split())
        assert after.stars == after.unexplained + after.ambiguous + after.natural_origin


@archive
def test_a_vetted_star_that_is_also_a_dusty_star_counts_in_both_groups(measured):
    m, _ = measured
    stars = m.star["stars"]
    also = stars.also_dusty_control.astype(bool)
    assert (also & (stars.group == "star")).any()
    d = pd.DataFrame([{k: v for k, v in judge(n, m).items() if k != "tests"} for n in stars.index[also | (stars.group == "dusty")]])
    c = status.controls(d, m).set_index("test")
    assert (c["known dusty stars, number"] == len(d)).all()
    assert c["known dusty stars"]["status ambiguous"] == (d.status == "ambiguous").sum()
