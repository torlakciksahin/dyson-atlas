"""The mixture of sources on the star and unrelated sources, for artificial positions."""
import numpy as np
import pytest

from dysonatlas.positions import accepted_radius, share_on_star, upper_limit


@pytest.mark.parametrize("true", [0.0, 0.5, 1.0])
def test_share_is_recovered(true):
    rng, n, error, radius = np.random.default_rng(2), 4000, 0.1, 1.0
    own = rng.random(n) < true
    distance = np.where(own, rng.rayleigh(error, n), radius * np.sqrt(rng.random(n)))
    best, limit = share_on_star(distance, np.full(n, error), radius)
    assert best == pytest.approx(true, abs=0.04)
    assert limit <= best


def test_accepted_radius():
    # a star far below the limit is accepted up to 3 sigma, one just below it hardly beyond its own distance
    limit = upper_limit(0.1, 0.1)
    assert accepted_radius(0.1, 1e-6, limit) == pytest.approx(0.3)
    assert accepted_radius(0.1, 0.0999, limit) == pytest.approx(0.1, abs=0.01)


def test_accepted_radius_needs_a_candidate():
    with pytest.raises(ValueError):
        accepted_radius(0.1, 0.3, 0.25)
