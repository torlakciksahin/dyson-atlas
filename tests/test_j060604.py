"""The models of J060604 against results that can be written down, and against bodies that are followed one by one."""
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from dysonatlas.config import DATA
from dysonatlas.j060604 import debris, ring, swarm
from dysonatlas.j060604.fits import MODELS, one
from dysonatlas.j060604.observations import NEAR_INFRARED, SPHEREX, Observations, planck, star

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data folder not found")
BODIES = dict(area=2.0, eccentricity=0.6, spread=0.15, width=1.2, reflectance=0.2, smallest=1.5, carbon=0.4)


def test_the_data_are_those_of_the_comparison():
    o = Observations()
    assert [len(d) for d in o.wise] == [23, 23, 1, 1] and len(o.spherex) == 1151 and o.number == (1199, 1281)


def test_all_measurements_of_detector_4_keep_the_first_ones():
    few, every = Observations(), Observations(all_detector_4=True)
    assert every.number == (1735, 1817)
    here = lambda o: set(zip(o.spherex.mjd, o.spherex.wavelength_um, o.spherex.value))
    assert here(few) < here(every)


@pytest.mark.parametrize("model", (swarm.eccentric, debris.bunched, swarm.collectors), ids=lambda m: m.__name__)
def test_bodies_spread_evenly_give_constant_light(model):
    light = model(dict(BODIES, temperature=500, width=10))
    for curves in (light.infrared, light.short):
        assert np.ptp(curves, axis=1).max() < 1e-9 * curves.max()


def test_a_sphere_on_a_circular_orbit_has_the_temperature_of_the_energy_balance():
    """278.3 K at 1 au from the Sun; the reflected share is missing in the heat and appears as starlight."""
    temperature = 278.3 * (2.1 / 1.4586**2) ** 0.25
    light = swarm.eccentric(dict(BODIES, eccentricity=0, spread=0, reflectance=0.3))
    reflected = 0.3 * 2.0 / (4 * np.pi * 1.4586**2)
    assert np.allclose(light.infrared[4:].mean(1), 0.7 * 2.0 * planck(SPHEREX, temperature) + reflected * star(SPHEREX), rtol=2e-3)
    assert light.short[1].mean() == pytest.approx(reflected, rel=1e-3)


def test_the_light_of_eccentric_orbits_is_that_of_bodies_followed_one_by_one():
    p = dict(BODIES, eccentricity=0.4, spread=0.1, reflectance=0.0)
    normal = lambda n: norm.ppf((np.arange(n) + 0.5) / n)  # n values that follow a normal distribution without chance
    e, behind = (x.ravel() for x in np.meshgrid(p["eccentricity"] + p["spread"] * normal(400), p["width"] * normal(1500)))
    light = swarm.eccentric(p).infrared[4 + 34]
    for k in (0, 48, 96):
        r = 1.4586 * (1 - e * np.cos(swarm.eccentric_anomaly(e, (2 * np.pi * k / 192 + behind + np.pi) % (2 * np.pi) - np.pi)))
        alone = p["area"] * planck(SPHEREX[34], 278.3 * (2.1 / r**2) ** 0.25).mean()
        assert light[k] == pytest.approx(alone, rel=0.01)


def test_a_face_of_the_ring_far_from_the_pair_is_as_warm_as_a_slope_lit_at_a_low_angle():
    """A face with the slope s at the distance r, lit from the centre: the height of the pair above it is h = -s (r - inner), so that the
    received light is L (n . d) / d^3. Flat faces get light only from stars above the plane."""
    shape = ring.Shape(1.0, 0.0, 1e-4, 0, 1.0, 0.2)
    axis = np.array([0.0, 0.0, 1.0])
    centre, normal, area = ring.face(shape, 0.5, axis)
    light = ring.received(centre, normal, ring.pair(shape, 8))
    r, height = np.hypot(centre[:, 0], centre[:, 1]), centre[:, 2]
    expected = 1361 * 2.1 * np.maximum(0.2 * r - height, 0) / np.sqrt(1.04) / np.hypot(r, height) ** 3
    assert np.allclose(light, expected, rtol=1e-3)
    assert area.sum() == pytest.approx(np.pi * (1.25**2 - 0.75**2) * np.sqrt(1.04), rel=1e-3)
    flat = ring.face(shape._replace(slope=0.0), 0.5, axis)
    assert np.allclose(ring.received(*flat[:2], ring.pair(shape, 8)), 0)


def test_a_fit_gives_the_published_row():
    published = pd.read_csv(DATA / "published/j060604.csv").set_index("model")
    for name in ("eccentric orbits", "precessing ring, flat faces"):
        row, _ = one(name)
        for c in ("chi2", "chi2_infrared"):
            assert row[c] == pytest.approx(published[c][name], rel=1e-3)
    assert list(published.index) == list(MODELS)


def test_table_8_comes_from_one_fit_of_all_values():
    """Both rows of numbers for one model against the published ones."""
    published = pd.read_csv(DATA / "published/j060604_table8.csv").set_index("model")
    reference, _ = one("sinusoid", True)
    row, _ = one("star-facing collectors", True)
    assert row["chi2_infrared"] - reference["chi2_infrared"] == pytest.approx(published.infrared_minus_sinusoid["star-facing collectors"], abs=0.3)
    assert row["chi2_grey_light"] == pytest.approx(published.chi2_grey_light["star-facing collectors"], abs=0.1)
