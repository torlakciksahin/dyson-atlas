"""The relaxed selection must accept several temperatures and still reject what was measured against a star."""
import numpy as np
import pandas as pd

from dysonatlas.selection import chance, criteria, field_galaxies

GOOD = dict(w3_excess_sigma=20.0, f=0.2, mixture_rms=0.05, mixture_chi2=2.0, rms=0.6, point_source_at_star=True, artefact_flag=False,
            absolute_g=5.0, field_count=0.05, local_count=0.05, position_u95=0.3, position_offset=0.1, image_note=None,
            w1_scatter=0.01, w2_scatter=0.01, fade_w1=0.0, fade_w2=0.0, radio_sigma=0.0, p_radio=0.1, galaxy_or_hydrocarbons=False, described_by_several=False, cause_note=None)


def table(**change):
    return pd.DataFrame([{**GOOD, **change}])


def test_several_temperatures_do_not_count_against_a_star():
    assert criteria(table()).all(axis=None)          # rms = 0.6 around one blackbody


def test_measured_problems_remove_a_star():
    for step, change in {"smooth": dict(mixture_chi2=30.0), "place": dict(point_source_at_star=False), "dwarf": dict(absolute_g=0.0),
                         "steady": dict(w2_scatter=0.2), "radio": dict(radio_sigma=9.0), "cause": dict(cause_note="young star")}.items():
        assert not criteria(table(**change))[step].any(), step


def test_missing_measurement_is_not_a_failure_before_the_last_steps():
    met = criteria(table(w1_scatter=np.nan, w2_scatter=np.nan, radio_sigma=np.nan))
    assert met.steady.all() and met.radio.all() and not met.measured.any()


def test_a_star_with_several_temperatures_is_not_judged_against_one():
    flagged = table(galaxy_or_hydrocarbons=True)
    assert not criteria(flagged).spectrum.any()
    several = flagged.assign(described_by_several=True)
    assert criteria(several).spectrum.all() and not criteria(several, dict(several=False)).spectrum.any()


def test_each_limit_from_both_sides():
    """A clean star with one value just on the wrong side of a limit fails that criterion only."""
    for step, change, good in (("excess", dict(w3_excess_sigma=4.9), dict(w3_excess_sigma=5.1)), ("excess", dict(f=0.009), dict(f=0.011)), ("excess", dict(mixture_rms=0.21), dict(mixture_rms=0.19)),
                               ("smooth", dict(mixture_chi2=9.1), dict(mixture_chi2=8.9)), ("dwarf", dict(absolute_g=1.4), dict(absolute_g=1.6)), ("steady", dict(w1_scatter=0.041), dict(w1_scatter=0.039)),
                               ("steady", dict(w2_scatter=0.046), dict(w2_scatter=0.044)), ("steady", dict(fade_w2=0.16), dict(fade_w2=0.14)), ("radio", dict(radio_sigma=4.1), dict(radio_sigma=3.9)),
                               ("measured", dict(position_offset=np.nan), {}), ("measured", dict(w2_scatter=np.nan), {})):
        met = criteria(table(**change)).iloc[0]
        assert not met[step] and met.drop([step]).all(), change
        assert criteria(table(**good)).all(axis=None), good


def test_the_product_uses_the_larger_count_and_the_radio_value():
    """Two red sources per circle around the star, 0.05 in the comparison fields: the larger number counts, and p_radio multiplies it."""
    s = table(field_count=0.05, local_count=2.0, position_u95=0.5, p_radio=0.04)
    n, product = chance(s)
    assert np.isclose(n[0], 2.0) and np.isclose(product[0], 0.08) and criteria(s)["product"].all()
    assert not criteria(table(field_count=0.05, local_count=2.0, position_u95=0.5, p_radio=0.06))["product"].any()
    assert np.isclose(chance(table(field_count=0.05, local_count=np.nan, position_u95=0.5, p_radio=1.0))[0][0], 0.05)


def test_no_position_gives_the_largest_area_and_no_radio_value_no_credit():
    s = table(field_count=0.02, local_count=0.03, position_u95=np.nan, p_radio=np.nan)
    n, product = chance(s)
    assert np.isclose(n[0], 0.12) and np.isclose(product[0], 0.12) and not criteria(s)["product"].any()
    assert np.isclose(chance(table(local_count=0.03, field_count=0.02, position_u95=9.0))[0][0], 0.12)


def test_only_red_and_point_like_sources_are_counted():
    star = pd.DataFrame([dict(excess_w3mag=10.0, excess_w3w4=2.0, excess_w3w4_error=0.3, excess_w2w3_low=1.0)])
    red = dict(w2=12.5, w3=10.0, w4=8.0, w4_error=0.1)
    count = lambda *rows: field_galaxies(star, pd.DataFrame(rows))[0]
    one = count(red, red)
    assert one > 0 and np.isclose(count(red, red, red | dict(w2=11.2)), one)  # W2 - W3 = 1.2 is not red
    assert np.isclose(count(red, red, red | dict(w2=9.0, w3=7.5, w4=5.5)), one)  # brighter than W3 = 8: a resolved galaxy
    assert np.isclose(count(red, red, red, red), 2 * one)
