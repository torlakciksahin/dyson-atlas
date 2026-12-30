"""Slope of the simulated stars, calibrated galaxy rule, upper limits for zero counts, completeness and limits for old stars."""
import numpy as np
import pandas as pd
import pytest

from stars import measured, of_class

from dysonatlas import fitting, galaxies, limits, outcome, selection
from dysonatlas.classes import in_words
from dysonatlas.config import DATA
from dysonatlas.fitting import CENTRES, MAX_P, MIN_FAILED, MIN_GAIN, SETS, SLOPE_SCATTER, TEMPERATURES

archive = pytest.mark.skipif(not DATA.exists(), reason="data folder not found")


@pytest.fixture(scope="module")
def star():
    return measured("I", 10)


@pytest.fixture(scope="module")
def templates():
    g = pd.read_parquet(DATA / "galaxy_spectra.parquet")
    return g[[f"f{i}" for i in range(len(CENTRES) + 5)]].values, g.name.values, g.z.values


def one_body(star):
    """The swarm models of a star of class I, as dysonatlas.classes builds them."""
    out = {}
    for n, s in star.sets.items():
        r = s["fit"](np.nan_to_num(s["y"]))
        out[n] = r["coef1"][0][0], r["coef1"][0][2] * star.bodies[r["t1"][0]], lambda y, fit=s["fit"]: fit(y)["chi1"], star.finer(n, np.nan_to_num(s["y"]), r["t1"][0])[3]
    return out


# ---- colour slope
@archive
def test_simulated_stars_have_the_chosen_slope(star, monkeypatch):
    bare, n = np.r_[1.0, 0.0, 0.0], SETS[2]
    assert SLOPE_SCATTER == 0.03
    with_slope = star.simulate(n, bare, 0, 4000, np.random.default_rng(1))
    monkeypatch.setattr(fitting, "SLOPE_SCATTER", 0.0)
    difference = with_slope - star.simulate(n, bare, 0, 4000, np.random.default_rng(1))
    s = star.sets[n]
    slope = difference[:, 0] / (s["scale"] * s["star"][0] * np.log(CENTRES[0] / 2.0))
    assert abs(slope.std() / 0.03 - 1) < 0.05 and abs(slope.mean()) < 0.002
    # the same slope in every bin and, with the weight 0.6, in the broad bands
    assert np.allclose(difference[:, : len(CENTRES)], slope[:, None] * s["scale"] * s["star"] * np.log(CENTRES / 2.0))
    assert np.allclose(difference[:, len(CENTRES):], slope[:, None] * s["scale"] * 0.6 * s["broad"])


# ---- galaxies
@archive
def test_all_galaxies_at_once_equal_one_fit_for_each(star, templates):
    s, y = star.sets[10], np.nan_to_num(star.sets[10]["y"])
    fit, few = s["fit"], templates[0][::500]
    base = np.r_[s["star"], s["broad"]]
    base = np.c_[base, s["scale"] * np.r_[np.log(CENTRES / 2.0), 0.6 * np.ones(5)] * base]
    z = np.r_[y[fit.use] / fit.error[fit.use], 0]
    for galaxy, chi2 in zip(few, galaxies.BestOf(s, few).each(y)):
        q, r_inv = fit._design(base, [galaxy])
        assert (r_inv @ (q.T @ z))[2] <= 0 and np.isinf(chi2) or chi2 == pytest.approx((z**2).sum() - ((q.T @ z) ** 2).sum(), rel=1e-6)


@archive
def test_a_swarm_with_one_temperature_survives_the_galaxy_rule(star, templates):
    """New random swarms, not those that set the limits. The old rule, without p, rejects many of them."""
    models, few = one_body(star), tuple(x[::7] for x in templates)
    rows, _, rates = galaxies.judge(of_class("I", 10), star, models, *few)
    for row in rows:
        n, rng = row["n_reference"], np.random.default_rng(99)
        brightness, _, chi2, between = models[n]
        new = star.simulate(n, np.r_[brightness, 0, 0], 0, 3000, rng, extra=between[rng.integers(20, size=3000)])
        gain = chi2(new) - galaxies.BestOf(star.sets[n], few[0])(new)[0]
        assert (gain > row["galaxy_limit"]).mean() < 0.02  # promised: 1 per cent
        assert row["galaxy_limit"] >= MIN_GAIN
    assert np.median([r["swarms_above_9"] for r in rows]) > 0.03
    assert rates["galaxy_false"] < 0.2  # the complete rule, on stars unlike the closest comparison stars


@archive
def test_a_real_galaxy_is_caught(templates):
    """A galaxy with the 12 micron flux of the excess of a star instead of the swarm."""
    star = measured("II", 8)
    spectra, names, z = templates
    models = one_body(star)
    k = np.flatnonzero((names == "ngc-6240") & (z < 0.01))[0]
    few = np.r_[np.arange(0, len(z), 7), k]
    for n, s in star.sets.items():
        s["y"] = models[n][0] * np.r_[s["star"], s["broad"]] + spectra[k] * models[n][1][galaxies.W3] / spectra[k, galaxies.W3]
    rows, by_type, rates = galaxies.judge(of_class("II", 8), star, one_body(star), spectra[few], names[few], z[few])
    assert sum(r["galaxy_gain"] > MIN_GAIN and r["galaxy_p"] < MAX_P for r in rows) >= MIN_FAILED
    assert rates["galaxy_rule_power"] > 0.9 and set(by_type.type) == set(names[few])


@archive
def test_the_random_numbers_belong_to_the_star(star, templates):
    few, models = tuple(x[::50] for x in templates), one_body(star)
    first, again, other = (galaxies.judge(name, star, models, *few, power=power)[0] for name, power in ((of_class("I", 10), True), (of_class("I", 10), False), (of_class("I", 12), False)))
    assert [r["galaxy_p"] for r in first] == [r["galaxy_p"] for r in again]
    assert [r["galaxy_limit"] for r in first] != [r["galaxy_limit"] for r in other]


def test_low_power_is_never_called_an_exclusion():
    assert in_words(False, 0.3, True) == "galaxy not excluded by the spectrum"
    assert in_words(False, np.nan, True) == "galaxy not excluded by the spectrum"
    assert in_words(True, 0.3, True) == "a galaxy fits better"


# ---- chance counts
def excess(w3):
    return pd.DataFrame([dict(excess_w3mag=w3, excess_w2w3_low=2.0, excess_w3w4=2.5, excess_w3w4_error=0.5)])


def test_a_count_of_zero_gets_an_upper_limit():
    fields = pd.DataFrame(dict(w2=[11.0, 13.0, 13.2], w3=[8.5, 10.0, 10.2], w4=[6.0, 7.5, 7.7], w4_error=0.1))
    area = np.pi * (selection.MATCH_RADIUS / 3600) ** 2 * selection.SURVEY_STARS
    assert selection.field_galaxies(excess(7.0), fields)[0] == 0
    assert selection.field_galaxies(excess(7.0), fields, upper=True)[0] == pytest.approx(-np.log(0.05) / selection.FIELD_AREA * area)
    measured = [selection.field_galaxies(excess(10.1), fields, upper)[0] for upper in (False, True)]
    assert measured[0] == measured[1] > 0


def test_the_upper_limit_does_not_change_the_rule():
    s = pd.DataFrame(dict(field_count=[0.0], field_count_upper=[0.36], local_count=[0.0], position_u95=[0.5], p_radio=[0.5]))
    assert selection.chance(s)[1][0] == 0 and selection.chance(s, "field_count_upper")[1][0] == pytest.approx(0.18)


@archive
def test_one_local_source_is_the_step_of_the_local_counts():
    local = pd.read_parquet(DATA / "selection.parquet").local_count.dropna()
    steps = local[local.between(0.01, 3)] / selection.ONE_LOCAL
    assert (abs(steps - steps.round()) < 0.001).all()


# ---- completeness
def test_the_completeness_asks_for_the_product():
    swarm = dict(fitted=True, w3_excess_sigma=20.0, f=0.2, mixture_chi2=1.0, position_sigma=1.0, absolute_g=5.0, w1_scatter=0.01, w2_scatter=0.01,
                 second_component_gain=0.0, second_component_sigma=0.0, rms=0.05, T=300.0, mixture_rms=0.05, f_true=0.2, several_temperatures=False)
    swarms = pd.DataFrame([{**swarm, "galaxies_within_position": n} for n in (0.0, 0.05, 1.0, 2.9)])
    out = selection.recovery(swarms, np.array([0.02, 0.05, 0.5, 1.0])).set_index("temperatures").loc["all"]
    assert out.strict_before_product == 1.0
    assert out.strict == pytest.approx((1 + 1 + 0.5 + 0.25) / 4)


# ---- limits for old stars
@pytest.fixture
def old_stars(monkeypatch, tmp_path):
    """1000 equal stars; the test says how bright they are at 12 and 22 micron and how many sources are open."""
    def make(w3_snr, w4_snr, sources):
        table = pd.DataFrame(dict(flux_1e13_w_m2=30.0, k=np.full(1000, 9.0), w3=8.95, w4=8.8, w3_snr=w3_snr, w4_snr=w4_snr, w3_flag_clean=True, w4_flag_clean=True))
        monkeypatch.setattr(limits, "data", lambda name: tmp_path / name)
        (tmp_path / "limits").mkdir(exist_ok=True)
        table.to_parquet(tmp_path / "limits/known_age_stars.parquet")
        pd.DataFrame(sources, columns=["open_at_0.01", "open_at_0.1", "doubtful_at_0.1"]).to_csv(tmp_path / "limits/known_age_open_sources.csv", index=False)
        monkeypatch.setattr(limits, "ImageTest", lambda: type("T", (), dict(on_star=lambda self: lambda snr: np.ones(len(snr))))())
        return limits.known_age_limits().set_index(["ratio", "T"])
    return make


@archive
def test_doubtful_sources_count_once_at_both_ratios(old_stars):
    out = old_stars(40.0, 5.0, [(True, True, False), (True, False, False), (False, False, True), (True, False, True), (False, True, False)])
    assert out.open_with_doubtful[0.1].iloc[0] == 4 and out.open_with_doubtful[0.01].iloc[0] == 5
    assert out.open_sources[0.1].iloc[0] == 2 and out.open_sources[0.01].iloc[0] == 3


@archive
def test_an_upper_limit_with_negative_signal_is_not_a_negative_error(monkeypatch, tmp_path):
    """Only 22 micron can find these swarms: 3.5 times the catalogue limit, which is seven errors if sigma = limit / 2."""
    limit = 10 ** (-0.4 * 8.8)
    light = 3.5 * limit / (0.1 / 1.1 * limits.Swarms().shape(150)[3])
    monkeypatch.setattr(limits, "data", lambda name: tmp_path / name)
    monkeypatch.setattr(limits, "ImageTest", lambda: type("T", (), dict(on_star=lambda self: lambda snr: np.ones(len(snr))))())
    (tmp_path / "limits").mkdir()
    pd.DataFrame([(True, True, False)], columns=["open_at_0.01", "open_at_0.1", "doubtful_at_0.1"]).to_csv(tmp_path / "limits/known_age_open_sources.csv", index=False)
    for snr in (-1.0, 0.0, np.nan, 1.0):
        pd.DataFrame(dict(flux_1e13_w_m2=light * 1e13, k=np.full(10, 12.0), w3=11.9, w4=8.8, w3_snr=40.0, w4_snr=snr, w3_flag_clean=False, w4_flag_clean=True)).to_parquet(tmp_path / "limits/known_age_stars.parquet")
        out = limits.known_age_limits().set_index(["ratio", "T"])
        assert out.would_enter_list[0.1, 150] == 10, snr


@archive
def test_rejected_stars_have_a_reason():
    out = pd.read_csv(DATA / "rejected.csv")
    assert out.reason.notna().all() and out.step.isin(list(outcome.STEPS)).all() and out.source_id.is_unique
    assert not out.source_id.isin(pd.read_csv(DATA / "status/stars.csv").query("group == 'star'").source_id).any()


@archive
def test_simulated_swarms_lie_between_the_steps_of_the_fit(star):
    """Their temperatures fill the step around the fitted one, and the fit pays for it: without errors no step describes them exactly."""
    n, i = 10, 9
    assert star.between.shape == (20, len(TEMPERATURES), len(CENTRES) + 5)
    low, high = star.between[0, i], star.between[-1, i]
    assert np.allclose(star.between[9:11, i].mean(0), star.bodies[i], rtol=2e-3)
    w4 = galaxies.W3 + 1
    assert star.bodies[i + 1, w4] < high[w4] < star.bodies[i, w4] < low[w4] < star.bodies[i - 1, w4]  # colder is brighter at 22 micron, relative to 12
    s = star.sets[n]
    base = 1.0 * np.r_[s["star"], s["broad"]]
    strength = 200 * s["e"][galaxies.W3]
    exact, off = (s["fit"](base + strength * b)["chi1"][0] for b in (star.bodies[i], low))
    assert exact < 0.01 < off


@archive
@pytest.mark.parametrize("part", [-0.25, 7 / 16])
def test_the_finer_fit_finds_a_temperature_between_the_steps(star, part):
    s, t = star.sets[10], TEMPERATURES[9] * (TEMPERATURES[1] / TEMPERATURES[0]) ** part
    body, strength = star.body(t), 200 * star.sets[10]["e"][galaxies.W3]
    y = np.r_[s["star"], s["broad"]] + strength * body
    chi2, brightness, swarm, around = star.finer(10, y, 9)
    assert chi2 < 1e-6 and brightness == pytest.approx(1, abs=1e-6) and np.allclose(swarm, strength * body)
    assert np.allclose(around[9:11].mean(0), swarm, rtol=2e-3) and around.shape == (20, len(body))


@archive
def test_the_swarm_dims_its_star(old_stars, monkeypatch):
    """Signal to noise of star plus swarm at 12 micron, as the image test receives it: both carry the factor 1/(1+ratio)."""
    received = []
    old_stars(40.0, 5.0, [(True, True, False)])
    monkeypatch.setattr(limits, "ImageTest", lambda: type("T", (), dict(on_star=lambda self: lambda snr: received.append(snr) or np.ones(len(snr))))())
    limits.known_age_limits()
    error, bare = 10 ** (-0.4 * 8.95) / 40, 10 ** (-0.4 * (9 - 0.068))
    swarm = 0.1 * 30e-13 * limits.Swarms().shape(300)[2]
    assert received[2][0] == pytest.approx((bare + swarm) / 1.1 / error)


@archive
def test_the_repeated_share_is_the_one_that_counts(star, templates, monkeypatch):
    few, models = tuple(x[::50] for x in templates), one_body(star)
    monkeypatch.setattr(galaxies, "MIN_GAIN", -np.inf)
    monkeypatch.setattr(galaxies, "too_close", lambda share, count: True)
    for r in galaxies.judge(of_class("I", 10), star, models, *few, power=False, repeat=5000)[0]:
        assert r["galaxy_p"] * 5001 == pytest.approx(round(r["galaxy_p"] * 5001)) and r["galaxy_p"] != r["galaxy_p_first"]
        assert abs(r["galaxy_p"] - r["galaxy_p_first"]) < 0.08  # five errors
