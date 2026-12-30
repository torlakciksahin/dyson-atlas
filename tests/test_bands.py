"""The WISE conversion against the numbers of the WISE Explanatory Supplement (section IV.4.h, tables 1 and 2)."""
import numpy as np
import pytest

from dysonatlas.bands import GRID, WAVELENGTH, Bands, blackbody
from dysonatlas.selection import wise_blackbody

RED = dict(w1=306.682, w2=170.663, w3=29.045, w4=8.284)  # zero points for F_nu ~ nu^-2
FLAT = dict(w1=309.540, w2=171.787, w3=31.674, w4=8.363)  # and for F_nu = constant


def test_a_flat_spectrum_keeps_its_flux():
    bands = Bands()
    for b in FLAT:
        assert bands.flux(np.ones(len(GRID)), b) == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("temperature, correction", [(100, 2.6588), (141, 1.4002), (200, 1.0006), (283, 0.8791), (400, 0.8622), (800, 0.9125)])
def test_published_corrections_at_12_micron(temperature, correction):
    ratio = Bands(shift_w4=False).flux(blackbody(GRID, temperature), "w3") / blackbody(WAVELENGTH["w3"], temperature)
    assert ratio * RED["w3"] / FLAT["w3"] == pytest.approx(correction, rel=1e-3)


def test_both_ways_to_observe_a_blackbody_agree():
    bands = Bands(shift_w4=False)
    for t in (200, 283, 400, 800):
        ours = np.array([bands.flux(blackbody(GRID, t), b) for b in FLAT])
        table = wise_blackbody(t)
        assert np.allclose(ours / ours[2], table / table[2], rtol=0.01)
