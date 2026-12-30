"""No two NEOWISE visits may be averaged into one, whatever the season in which a star was observed."""
import numpy as np
import pandas as pd
import pytest

from dysonatlas.visits import align, residuals


@pytest.mark.parametrize("season", np.arange(0, 0.5, 0.05))
def test_every_visit_is_used(season):
    rng = np.random.default_rng(1)
    year = 2014 + season + np.arange(20) / 2 + rng.normal(0, 0.02, 20)
    rows = [pd.DataFrame(dict(star="A", object=k, is_neighbour=k > 0, year=year, half_year=np.round(year * 2).astype(int),
                              w2=12 + rng.normal(0, 0.01, 20), w2_error=0.01)) for k in range(6)]
    r, _ = residuals(align(pd.concat(rows, ignore_index=True)), "w2")
    assert r[0].count() == 20


def test_star_without_visits():
    v = pd.DataFrame(dict(star="A", object=[1] * 10, is_neighbour=True, year=2014 + np.arange(10) / 2, half_year=0, w2=12.0, w2_error=0.01))
    r, _ = residuals(align(v), "w2")
    assert r is None
