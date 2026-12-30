"""Checks on artificial stars, for which the right answer is known. They need the data folder."""
import numpy as np
import pytest

from stars import measured

from dysonatlas.bands import GRID, Bands, blackbody
from dysonatlas.config import DATA
from dysonatlas.fitting import MAX_P, MIN_FAILED, MIN_GAIN, SETS, TEMPERATURES

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data folder not found")


@pytest.fixture(scope="module")
def star():
    return measured("II", 8)


def test_wise_fluxes_need_no_correction_for_the_reference_spectrum():
    """WISE flux densities are defined for a spectrum proportional to nu^-2."""
    bands = Bands()
    for b in ("w1", "w2", "w3", "w4"):
        assert bands.flux(GRID**2.0 / bands.wavelength[b] ** 2, b) == pytest.approx(1, rel=0.12)


def test_blackbody_peaks_where_it_should():
    grid = np.geomspace(5, 60, 4000)
    assert grid[blackbody(grid, 300).argmax()] == pytest.approx(5099 / 300, rel=0.01)


def test_second_temperature_never_makes_the_fit_worse(star):
    n = SETS[0]
    s = star.sets[n]
    r = s["fit"](star.simulate(n, s["fit"](np.nan_to_num(s["y"]))["coef1"][0], 10, 50, np.random.default_rng(1)))
    assert (r["gain"] >= 0).all()


def artificial(star, warm):
    """Failed sets for a star with one body at about 250 K, with or without a second one of equal luminosity."""
    rng, n = np.random.default_rng(5), SETS[-1]
    body = int(np.argmin(abs(TEMPERATURES - 250)))
    coef = star.sets[n]["fit"](np.nan_to_num(star.sets[n]["y"]))["coef1"][0]
    extra = 0.0
    if warm:
        j = int(np.argmin(abs(TEMPERATURES - warm)))
        power = TEMPERATURES**4 / blackbody(12.0, TEMPERATURES)
        extra = coef[2] * power[body] / power[j] * star.bodies[j]
    spectra = star.simulate(n, coef, body, 1000, rng, extra=extra)
    failed = np.zeros(1000, int)
    for m in SETS:
        s = star.sets[m]
        null = np.sort(s["fit"](star.simulate(m, coef, body, 1000, rng))["gain"])[::-1]
        failed += s["fit"](spectra)["gain"] > max(MIN_GAIN, null[int(1000 * MAX_P)])
    return (failed >= MIN_FAILED).mean()


def test_single_blackbody_passes_and_two_fail(star):
    # Each set alone rejects 1 per cent. The five sets together reject 6.3 +- 0.4 per cent of spectra like the 16 nearest stars,
    # with and without the scatter of the slope, because the smaller sets do not contain all of these stars.
    assert artificial(star, None) < 0.09
    assert artificial(star, 750) > 0.95
