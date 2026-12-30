"""The swarms of the first figure, and that every figure is listed."""
from pathlib import Path

import numpy as np

from dysonatlas.figures.__main__ import FIGURES
from dysonatlas.figures.swarms import ONE, SEVERAL, distance, spectrum


def test_both_swarms_return_the_light_that_they_take():
    wavelength = np.geomspace(0.05, 5000, 20000)
    for swarm in (ONE, SEVERAL):
        star, parts = spectrum(wavelength, swarm)
        whole = lambda y: ((y[1:] + y[:-1]) / 2 * np.diff(np.log(wavelength))).sum()
        assert abs(whole(sum(parts.values())) - 0.1) < 1e-3
        assert abs(whole(star + sum(parts.values())) - 1) < 1e-3


def test_distance_of_a_black_collector():
    assert abs(distance(278.3) - 1) < 1e-9
    assert abs(distance(139.15) - 4) < 1e-9


def test_every_figure_is_listed():
    files = {p.stem for p in Path(__file__).parents[1].glob("dysonatlas/figures/*.py")} - {"__init__", "__main__", "style"}
    assert files == set(FIGURES)
