"""The period search must find a known period on the uneven WISE dates, including one of about 50 d."""
import numpy as np
import pytest

from dysonatlas.periodic import scan, separate_minima

DATES = np.array([55276, 55469, 56740, 56932, 57099, 57294, 57458, 57661, 57823, 58025, 58182, 58390, 58546, 58756, 58912, 59120,
                  59278, 59486, 59642, 59852, 60009, 60216, 60373], float)


@pytest.mark.parametrize("period", [670.8, 143.2, 48.3])
def test_known_period(period):
    rng = np.random.default_rng(2)
    f = 0.6 + 0.2 * np.sin(2 * np.pi * DATES / period) + rng.normal(0, 0.015, len(DATES))
    periods = 1 / np.arange(1 / 2000, 1 / 40, 1 / 200000)
    chi2, size = scan(DATES, f, np.full(len(DATES), 0.015), periods, np.ones((len(DATES), 1)))
    best = separate_minima(periods, chi2, np.ptp(DATES))[0]
    assert abs(periods[best] / period - 1) < 0.01
    assert abs(size[best] - 0.2) < 0.03
