"""A galaxy added to an star must be recognised, and so must a blackbody."""
import numpy as np
import pandas as pd
import pytest

from stars import measured

from dysonatlas import galaxies
from dysonatlas.config import DATA
from dysonatlas.fitting import CENTRES, TEMPERATURES

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data folder not found")


@pytest.fixture(scope="module")
def star():
    return measured("II", 8)


@pytest.fixture(scope="module")
def templates():
    g = pd.read_parquet(DATA / "galaxy_spectra.parquet")
    g = g[g.z.round(2).isin([0.0, 0.81, 1.5])]
    return g[[f"f{i}" for i in range(len(CENTRES) + 5)]].values, g.name.values, g.z.values


def with_source(star, spectrum):
    """The star without noise plus a source with the 12-micron flux of such a star, 11 mJy."""
    for s in star.sets.values():
        bare = np.r_[s["star"], s["broad"]] * s["scale"]
        s["y"] = bare + 11.0 * spectrum
    return star


def test_blackbody(star, templates):
    body = star.bodies[np.abs(TEMPERATURES - 250).argmin()]
    for r in galaxies.compare(with_source(star, body), *templates):
        assert r["chi2_blackbody"] < 1 and r["best_difference"] > 0


def test_galaxy(star, templates):
    spectra, names, z = templates
    k = np.flatnonzero((names == "ngc-6240") & (z < 0.01))[0]
    for r in galaxies.compare(with_source(star, spectra[k]), *templates):
        assert r["best_galaxy"] == "ngc-6240" and r["best_difference"] < -50
