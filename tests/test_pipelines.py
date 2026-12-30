"""The two pipelines that measure the stars of the vetting sample."""
import numpy as np
import pandas as pd
import pytest

from dysonatlas import pipelines, second_pipeline
from dysonatlas.bands import Bands
from dysonatlas.config import DATA
from dysonatlas.fitting import CENTRES, TEMPERATURES, bandwise

archive = pytest.mark.skipif(not DATA.exists(), reason="data folder not found")


@pytest.fixture(scope="module")
def star():
    s = pd.read_csv(DATA / "status/stars.csv")
    return s[(s.group == "star") & (s.A0 > 1)].star.iloc[0]


def test_extinction_law():
    assert pipelines.extinction(0.55) == pytest.approx(1, abs=0.01)
    assert pipelines.extinction([1.25, 2.2]) == pytest.approx([0.282, 0.114], abs=0.01)  # table 3 of Cardelli et al. (1989)


@archive
def test_star_and_swarm_are_reddened_alike(star):
    s, _ = pipelines.make(star)
    a0 = pd.read_csv(DATA / "status/stars.csv").set_index("star").A0[star]
    i = 20
    ratio = s.bodies[i] / bandwise(Bands(), TEMPERATURES[i])
    assert np.allclose(ratio[:len(CENTRES)], 10 ** (-0.4 * a0 * pipelines.extinction(CENTRES)))
    assert (ratio < 1).all() and ratio[-3] > ratio[0]


@archive
def test_a_star_is_never_compared_with_itself():
    reference = pd.read_parquet(DATA / "status/comparison_stars.parquet").source_id
    i = reference.iloc[0]
    assert i not in pipelines.Comparison(Bands(), 0.0, without=i).teff.index
    assert i in pipelines.Comparison(Bands(), 0.0).teff.index


@archive
def test_enlarged_errors_are_larger(star):
    scatter = pd.read_csv(DATA / "status/surplus12.csv").set_index("star").loc[star]
    _, row = pipelines.make(star)
    wide = pipelines.enlarge(row, scatter)
    assert wide.w1sigmpro == pytest.approx(np.hypot(row.w1sigmpro, scatter.w1_scatter))
    assert wide.w3sigmpro == pytest.approx(np.hypot(row.w3sigmpro, scatter.w2_scatter))


@archive
def test_the_second_pipeline_gives_the_12_micron_light_of_the_long_run(star):
    old = pd.read_csv(DATA / "status/surplus12.csv").set_index("star").loc[star]
    for enlarged, column in ((False, "second_sigma"), (True, "second_sigma_enlarged")):
        assert second_pipeline.measure(star, enlarged, count=20)["sigma_12"] == pytest.approx(old[column], abs=0.01)


@archive
def test_a_body_put_in_comes_out(star):
    s = second_pipeline.Fit(star)
    y = s.star + 0.5 * s.bodies[:, 20] * np.abs(s.star).max() / np.abs(s.bodies[:, 20]).max()
    chi2, place, _ = s.best(y[None], s.single)
    assert chi2[0] < 1e-6 and place[0] == 20


@archive
def test_a_star_without_a_gain_at_12_micron_gets_the_share_one():
    """Rounding must not make a gain of zero look larger than the zeros of the simulated stars."""
    old = pd.read_csv(DATA / "status/surplus12.csv")
    for name in old[(old.first_gain == 0) & (old.first_p == 1)].star[:12]:
        assert pipelines.surplus_12(pipelines.make(name)[0], 20) == 1, name
