"""The limit of 1000 K must compare like with like, and the fit must recover a simulated excess."""
import numpy as np
import pandas as pd
import pytest

from dysonatlas import high_fraction as h
from dysonatlas.config import data

STARS = pd.read_csv(data("high_fraction_photometry.csv"), dtype={"source_id": str, "left_out": str}).fillna({"left_out": ""}).set_index("star", drop=False)


@pytest.mark.parametrize("star", ["J163828.69-534432.7", "J180413.75-465945.3"])
def test_the_limit_costs_nothing_if_the_best_fit_obeys_it(star):
    r = h.fit(STARS.loc[star])
    assert r["delta_chi2"] >= 0
    if max(r["t1_1800"], r["t2_1800"]) <= h.LIMIT:
        assert r["delta_chi2"] == 0 and r["f"] == r["f_1800"]
    assert r["kept"] == star.startswith("J163828")


def test_f_does_not_depend_on_the_parallax():
    star = STARS.iloc[0].copy()
    f = h.fit(star)["f"]
    star["parallax"] *= 1.2
    assert h.fit(star)["f"] == f


def test_known_excess_is_recovered():
    locus, i = pd.read_csv(data("photosphere_locus.csv")), 15
    star = locus.loc[i, [f"f_{b}" for b in h.BANDS]].to_numpy(float)
    k = int(np.argmin(abs(h.TEMPERATURES - 400)))
    body = 0.2 * locus.bolometric[i] / (5.6704e-5 * h.TEMPERATURES[k] ** 4 / np.pi) * h.blackbodies()[k]
    s = h.solutions(star + body, 0.05 * (star + body), np.ones(10, bool), 0.0, 0.1)
    best = s[np.argmin(s[:, 0])]
    assert best[0] < 1e-6 and abs(best[1] - 0.2) < 1e-3


def test_published_table():
    t = pd.read_csv(data("published/high_fraction.csv"))
    assert t.kept.sum() == 10 and (t.kept == (t.delta_chi2 < h.KEPT)).all()
