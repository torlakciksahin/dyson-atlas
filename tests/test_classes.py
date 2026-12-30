"""The two classes of SEDs: artificial stars with one temperature, with a wide spread of temperatures and with a silicate-like peak."""
import numpy as np
import pandas as pd

from dysonatlas.classes import smooth_shapes, surplus, verdict
from dysonatlas.galaxies import BestOf
from dysonatlas.fitting import CENTRES, TEMPERATURES, Fitter


def star(extra, noise=0.01):
    """A flat star with 41 bins and four bands (made up), and the blackbodies relative to 12 micron."""
    wave = np.r_[CENTRES, 3.35, 4.6, 11.56, 22.8, 10.64]
    planck = lambda w, t: w**-3.0 / np.expm1(14387.77 / (w * t))
    bodies = np.array([planck(wave, t) / planck(12.0, t) for t in TEMPERATURES])
    light = 10 * (2.2 / wave) ** 2
    y = light + extra(bodies)
    e = noise * y
    y[-1] = np.nan
    s = dict(star=light[:len(CENTRES)], broad=light[len(CENTRES):], scale=1.0, y=y, e=e)
    s["fit"] = Fitter(s["star"], s["broad"], e, 1.0, bodies, np.isfinite(y))
    return s, bodies


def test_a_smooth_distribution_is_recovered():
    _, bodies = star(lambda b: 0 * b[0])
    shapes, names = smooth_shapes(bodies)
    k = names.index((0, TEMPERATURES[4], TEMPERATURES[16]))
    s, _ = star(lambda b: 5 * shapes[k])
    chi2, best, amplitude = BestOf(s, shapes)(np.nan_to_num(s["y"]))
    assert chi2[0] < 1e-6 and abs(amplitude[0] / 5 - 1) < 1e-3
    assert s["fit"](np.nan_to_num(s["y"]))["chi1"][0] > 25  # one temperature cannot do this


def test_surplus_sees_a_peak_narrower_than_a_blackbody():
    s, bodies = star(lambda b: 5 * b[8])
    assert abs(surplus(s, bodies)) < 0.1
    s["y"][len(CENTRES) + 2] *= 1.5
    assert surplus(s, bodies) > 3


def test_verdict_follows_the_written_rule():
    base = dict(star="x", chi2_one=50.0, chi2_two=20.0, chi2_smooth=22.0, gain=30.0, T_one=300, T_cool=200, T_warm=600,
                slope=0, T_outer=150, T_inner=700, w3_surplus=0.0, share_one=0.01, share_several=0.2, n_points=45, teff_assumed=False,
                galaxy_gain=-10.0, galaxy_p=0.5, galaxy_power=0.9, galaxy_rule_power=0.9, galaxy_false=0.01)
    make = lambda fails, p: pd.DataFrame([dict(base, fails=i < fails, p_two=p, p_smooth=p) for i in range(5)])
    assert verdict(make(2, 0.001))["kind"] == "I"
    assert verdict(make(3, 0.5))["kind"] == "II"
    assert verdict(make(3, 0.001))["kind"] == "neither"
    assert verdict(make(2, 0.001))["excess_share_w2"] == 0.01 and verdict(make(3, 0.5))["excess_share_w2"] == 0.2
    assert not verdict(make(5, 0.5))["galaxy_better"]
    assert verdict(make(5, 0.5).assign(galaxy_gain=15.0, galaxy_p=0.001))["galaxy_better"]
    assert not verdict(make(5, 0.5).assign(galaxy_gain=15.0, galaxy_p=0.02))["galaxy_better"]  # a gain that real swarms often reach


def test_a_galaxy_needs_three_sets():
    sets = pd.DataFrame([dict(star="x", fails=False, p_two=0.5, p_smooth=0.5, gain=1.0, T_one=300, T_cool=200, T_warm=600, slope=0, T_outer=150, T_inner=700, w3_surplus=0.0,
                              share_one=0.01, share_several=0.2, n_points=45, teff_assumed=False, galaxy_gain=20.0, galaxy_p=p, galaxy_power=0.9, galaxy_rule_power=0.9, galaxy_false=0.01) for p in (0.001, 0.001, 0.02, 0.3, 0.3)])
    assert not verdict(sets)["galaxy_better"]
    sets.loc[2, "galaxy_p"] = 0.001
    assert verdict(sets)["galaxy_better"] and verdict(sets)["galaxy_sets"] == 3
