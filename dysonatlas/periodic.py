"""Periods of the three stars with periodic infrared excesses, from WISE, Gaia and SPHEREx separately.

A sinusoid with a free level is fitted at every trial period. For Gaia a straight line in time and a step at the
decontamination of its optics in 2016 August are free as well. The SPHEREx data of J060604 cover less than one cycle of 671 d:
there the 670.8-d sinusoid is always included and a second, faster modulation is searched for.

    python -m dysonatlas.periodic

Output: periodic.csv, the three deepest minima of chi-squared for each light curve.
"""
import numpy as np
import pandas as pd

from .config import data, results

SLOW = 670.8
DECONTAMINATION = 57622.0


def waves(t, period):
    x = 2 * np.pi * (t - 58000) / period
    return np.c_[np.cos(x), np.sin(x)]


def fit(columns, value, error):
    """chi-square and coefficients of a linear fit."""
    a = columns / error[:, None]
    b = np.linalg.lstsq(a, value / error, rcond=None)[0]
    return float(((value / error - a @ b) ** 2).sum()), b


def scan(t, value, error, periods, base):
    """chi-square and semi-amplitude at every trial period."""
    out = [fit(np.c_[base, waves(t, p)], value, error) for p in periods]
    return np.array([c for c, _ in out]), np.array([np.hypot(*b[-2:]) for _, b in out])


def separate_minima(periods, chi2, span, n=3):
    """The n deepest minima that differ by more than one cycle over the length of the data."""
    kept = []
    for i in np.argsort(chi2):
        if all(abs(1 / periods[i] - 1 / periods[j]) > 1 / span for j in kept):
            kept.append(i)
        if len(kept) == n:
            break
    return kept


def main():
    table = pd.read_csv(data("periodic_stars.csv"))
    rows = []
    for (star, source), d in table.groupby(["star", "source"], sort=True):
        t, f, e = d.mjd.values, d.value.values, d.error.values
        base = np.ones((len(t), 1))
        periods = 1 / np.arange(1 / 2000, 1 / 40, 1 / 200000)
        if source.startswith("wise"):
            e = np.hypot(e, 0.01 * f)
        elif source.startswith("gaia"):
            base = np.c_[base, (t - 58000) / 1000, t > DECONTAMINATION]
        else:
            base = np.c_[base, waves(t, SLOW)]
            periods = np.arange(30, 90, 0.25)
        chi2, size = scan(t, f, e, periods, base)
        for rank, i in enumerate(separate_minima(periods, chi2, np.ptp(t)), 1):
            rows.append(dict(star=star, source=source, points=len(t), rank=rank, period_d=round(periods[i], 2),
                             semi_amplitude=round(size[i], 5), chi2=round(chi2[i], 2), chi2_without=round(fit(base, f, e)[0], 2)))
    out = pd.DataFrame(rows)
    out.to_csv(results("periodic.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
