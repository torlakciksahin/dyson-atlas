"""Single-temperature or multi-temperature? The class of an infrared excess, and its comparison with galaxies.

  class I    single-temperature: at most two of the five template sets reject one blackbody (dysonatlas.fitting)
  class II   multi-temperature: three or more sets reject it, and with at least three sets two blackbodies or a smooth
             distribution of temperatures describe the data (p > 0.01)
  neither    unclassified

For the smooth distribution the luminosity per logarithmic interval of temperature is a power law between two temperatures from 120 to
1700 K. The values of p are the shares of simulated stars with the fitted distribution whose chi-squared is at least that of the real star.

Further columns: `w3_surplus`, the 12 micron flux above the best sum of blackbodies in units of its error (no sum has a peak narrower
than one blackbody); `galaxy_gain`, the decrease of chi-squared if a galaxy replaces the swarm model of the class; `galaxy_p`, the share of
simulated swarms with at least this gain (dysonatlas.galaxies); `galaxy_power`, the share of real galaxies of the same brightness that a set
recognises, and `galaxy_rule_power`, the share that the complete rule recognises; `galaxy_false`, the share of simulated swarms that it
wrongly calls galaxies; `excess_share_w2`, the share of the light at 4.6 micron that comes from the excess.

    python -m dysonatlas.classes

This step classifies the seven stars whose spectrum a galaxy fitted better than one blackbody (spectrum_criterion.csv, reason "galaxy"),
because the relaxed selection compares them with several blackbodies (dysonatlas.selection). The stars of the vetting sample are
classified by dysonatlas.pipelines with the same functions. Output: classes_sets.csv (one row for each template set), classes.csv and
classes_galaxy_power.csv (the power for each type of galaxy).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .bands import Bands, blackbody
from .config import data, results
from .fitting import CENTRES, MAX_P, MIN_FAILED, MIN_GAIN, OFFSETS, TEMPERATURES, Reference, Star, one_temperature_test
from .galaxies import REPEAT, SIMULATIONS, W3, BestOf, compare, faint_enough, judge

SLOPES = (-4, -2, -1, 0, 1, 2, 4)
MAX_W3_SURPLUS = 3.0
W2 = len(CENTRES) + 1  # place of W2 among the data
LOW_POWER = 0.8  # for the wording only


def smooth_shape(bodies, temperatures, i, j, q):
    """Spectrum of dL/dlnT ~ T^q from the i-th to the j-th temperature, relative to 12 micron."""
    t = temperatures[i:j + 1]
    w = (t / t[-1]) ** float(q) * blackbody(12.0, t) / t**4
    return w @ bodies[i:j + 1] / w.sum()


def smooth_shapes(bodies):
    """All these spectra on the grid of temperatures, and their description."""
    places = [(i, j, q) for i in range(len(TEMPERATURES)) for j in range(i + 1, len(TEMPERATURES)) for q in SLOPES]
    return np.array([smooth_shape(bodies, TEMPERATURES, *p) for p in places]), [(q, TEMPERATURES[i], TEMPERATURES[j]) for i, j, q in places]


def surplus(s, bodies):
    """W3 above the best mixture of blackbodies, in units of its error. W3 itself takes part in the fit."""
    fit, star = s["fit"], np.r_[s["star"], s["broad"]]
    a = np.c_[star, s["scale"] * np.r_[np.log(CENTRES / 2.0), 0.6 * np.ones(5)] * star, bodies.T]
    a = np.c_[a, -a[:, 1]]  # the slope may have either sign
    weight = 1 / fit.error[fit.use]
    prior = np.zeros(a.shape[1])
    prior[1], prior[-1] = 1 / 0.03, -1 / 0.03
    x, _ = nnls(np.r_[a[fit.use] * weight[:, None], prior[None]], np.r_[np.nan_to_num(s["y"])[fit.use] * weight, 0])
    return (s["y"][W3] - a[W3] @ x) / fit.error[W3]


def class_of(sets):
    """The class, and how many sets fail and are described."""
    failed = int(sets.fails.sum())
    described = int(((sets.p_two > MAX_P) | (sets.p_smooth > MAX_P)).sum())
    return "I" if failed < MIN_FAILED else "II" if described >= MIN_FAILED else "neither", failed, described


def classify(name, star, galaxies, count=2000, seed=7, galaxy_count=SIMULATIONS, repeat=REPEAT):
    """One row for each template set, and the power against each type of galaxy."""
    shapes, names = smooth_shapes(star.bodies)
    rows, rng = one_temperature_test(name, star, count), np.random.default_rng(seed)
    one_body, several = {}, {}  # the swarm models, as dysonatlas.galaxies.judge wants them
    for r in rows:
        n = r["n_reference"]
        s = star.sets[n]
        y, smooth = np.nan_to_num(s["y"]), BestOf(s, shapes)
        first = s["fit"](y)
        chi2, k, amplitude = smooth(y)
        coefficient = np.linalg.lstsq(np.r_[smooth.base[s["fit"].use] / s["fit"].error[s["fit"].use][:, None], [[0, 1 / 0.03]]],
                                      np.r_[(y - amplitude[0] * shapes[k[0]])[s["fit"].use] / s["fit"].error[s["fit"].use], 0], rcond=None)[0]
        none = np.r_[coefficient[0], coefficient[1], 0.0]
        sim = star.simulate(n, none, 0, count, rng, extra=amplitude[0] * shapes[k[0]])
        r["chi2_smooth"], r["p_smooth"] = chi2[0], (1 + (smooth(sim)[0] >= chi2[0]).sum()) / (1 + count)
        r["slope"], r["T_outer"], r["T_inner"] = names[k[0]]
        c = first["coef1"][0]
        body = max(first["t1"][0], 0)
        one_body[n] = c[0], c[2] * star.bodies[body], lambda y, fit=s["fit"]: fit(y)["chi1"], star.finer(n, y, body)[3] if c[2] > 0 else np.zeros((1, len(y)))
        q, outer, inner = names[k[0]]
        i, j = (int(np.argmin(abs(TEMPERATURES - t))) for t in (outer, inner))
        spread = np.array([smooth_shape(b, TEMPERATURES * (TEMPERATURES[1] / TEMPERATURES[0]) ** u, i, j, q) for u, b in zip(OFFSETS, star.between)])
        several[n] = coefficient[0], amplitude[0] * shapes[k[0]], lambda y, fit=s["fit"], smooth=smooth: np.minimum(fit(y)["chi2"], smooth(y)[0]), amplitude[0] * spread
        if first["t2"][0] >= 0:
            i, j = s["fit"].pairs[first["t2"][0]]
            c = first["coef2"][0]
            two = c[2] * star.bodies[i] + c[3] * star.bodies[j]
            if first["chi2"][0] <= chi2[0]:
                several[n] = c[0], two, several[n][2], star.finer(n, y, i, j)[3]
            sim = star.simulate(n, np.r_[c[0], c[1], c[2]], i, count, rng, extra=c[3] * star.bodies[j])
            r["p_two"] = (1 + (s["fit"](sim)["chi2"] >= first["chi2"][0]).sum()) / (1 + count)
        else:  # a second blackbody does not improve the fit
            r["p_two"] = np.nan
        r["share_one"] = one_body[n][1][W2] / y[W2]
        r["share_several"] = (several[n][1] if first["t2"][0] >= 0 or chi2[0] < first["chi2"][0] else one_body[n][1])[W2] / y[W2]
        r["w3_surplus"] = surplus(s, star.bodies)
    by_type = None
    if len(set(galaxies[1])) > 1:
        models = one_body if class_of(pd.DataFrame(rows))[0] == "I" else several
        judged, by_type, rates = judge(name, star, models, *galaxies, count=galaxy_count, repeat=repeat)
        against = compare(star, *galaxies)
    else:  # every galaxy as bright as the excess would outshine the star in red light
        judged = [dict(galaxy_gain=-np.inf, galaxy_p=1.0, galaxy_p_first=1.0, galaxy_limit=np.nan, swarms_above_9=np.nan, galaxy_power=np.nan)] * len(rows)
        against, rates = [dict(chi2_blackbody=0.0, best_difference=np.inf, best_galaxy="", redshift=np.nan)] * len(rows), dict(galaxy_false=np.nan, galaxy_rule_power=np.nan)
    for r, g, j in zip(rows, against, judged):
        r["chi2_galaxy"], r["galaxy"], r["redshift"] = g["chi2_blackbody"] + g["best_difference"], g["best_galaxy"], g["redshift"]
        r.update({**j, **rates})
    return rows, by_type


def in_words(better, power, possible, gain=0.0):
    """What the comparison with galaxies says. A star that passes with low power has not been shown to be without one."""
    if better:
        return "a galaxy fits better"
    if not possible:
        return "every galaxy is too bright in red light"
    if gain > MIN_GAIN:
        return "a galaxy fits better, but within the range of simulated swarms"
    return "no galaxy fits better" if power >= LOW_POWER else "galaxy not excluded by the spectrum"


def verdict(sets):
    """The class of one star from its five rows."""
    kind, failed, described = class_of(sets)
    speaks = int(((sets.galaxy_gain > MIN_GAIN) & (sets.galaxy_p < MAX_P)).sum())
    better, power = speaks >= MIN_FAILED, sets.galaxy_rule_power.iloc[0]
    m = sets.sort_values("gain").iloc[len(sets) // 2]
    return dict(star=sets.star.iloc[0], kind=kind, failed_sets=failed, described_sets=described, gain=m.gain, T_one=m.T_one, T_cool=m.T_cool, T_warm=m.T_warm,
                p_two=sets.p_two.median(), p_smooth=sets.p_smooth.median(), slope=m.slope, T_outer=m.T_outer, T_inner=m.T_inner,
                excess_share_w2=(sets.share_one if kind == "I" else sets.share_several).median(), w3_surplus=sets.w3_surplus.median(), above_blackbodies=bool(sets.w3_surplus.median() > MAX_W3_SURPLUS),
                galaxy_gain=sets.galaxy_gain.median(), galaxy_sets=speaks, galaxy_p_third=np.sort(sets.galaxy_p)[MIN_FAILED - 1], galaxy_better=better,
                galaxy_power=sets.galaxy_power.median(), galaxy_rule_power=power, galaxy_false=sets.galaxy_false.iloc[0],
                galaxy_verdict=in_words(better, power, np.isfinite(sets.galaxy_gain).any(), sets.galaxy_gain.median()), n_points=int(m.n_points), teff_assumed=bool(sets.teff_assumed.iloc[0]))


def one(name, source_id, count=20000, galaxy_count=SIMULATIONS, repeat=REPEAT):
    bands = Bands()
    visits = pd.read_parquet(data("spectrum_criterion_visits.parquet"), filters=[("source_id", "==", source_id)])
    if visits.empty:  # WISE alone would put every star into class I
        raise ValueError(f"no SPHEREx visits of {name} ({source_id})")
    visits = visits.drop_duplicates(["wavelength_um", "flux_mjy"]).astype(dict(wavelength_um=float, flux_mjy=float, error_mjy=float))
    light = pd.read_parquet(data("spectrum_criterion_photometry.parquet")).set_index("source_id").loc[source_id]
    star = Star(visits, light, Reference(bands), bands)
    table = pd.read_parquet(data("galaxy_spectra.parquet")).sort_values(["name", "z"], kind="stable")  # the power draws galaxies by their place
    s = star.sets[10]
    faint = faint_enough(table, max(np.nan_to_num(s["y"][W3]) - s["broad"][2] * s["scale"], 0), light.rp)
    spectra = table[[f"f{i}" for i in range(len(CENTRES) + 5)]].values[faint]
    return classify(name, star, (spectra, table.name.values[faint], table.z.values[faint]), count, galaxy_count=galaxy_count, repeat=repeat)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--stars", nargs="*", help="stars of spectrum_criterion.csv (default: all seven)")
    a.add_argument("--processes", type=int, default=4)
    a.add_argument("--simulations", type=int, default=20000)
    a.add_argument("--galaxy-simulations", type=int, default=SIMULATIONS, help="simulated swarms for the comparison with galaxies")
    a.add_argument("--galaxy-repeat", type=int, default=REPEAT, help="the same if the first result is too close to the limit; 0: never repeat")
    a = a.parse_args(argv)
    listed = pd.read_csv(data("spectrum_criterion.csv"), dtype={"source_id": "int64"}).query("reason == 'galaxy'")
    if unknown := set(a.stars or []) - set(listed.star):
        raise SystemExit("not in spectrum_criterion.csv: " + " ".join(sorted(unknown)))
    listed = listed[listed.star.isin(a.stars)] if a.stars else listed
    rows, out, power, n = [], [], [], len(listed)
    with ProcessPoolExecutor(a.processes) as pool:
        for star, (sets, by_type) in zip(listed.star, pool.map(one, listed.star, listed.source_id, [a.simulations] * n, [a.galaxy_simulations] * n, [a.galaxy_repeat] * n)):
            rows += sets
            power += [by_type.assign(star=star)] if by_type is not None else []
            out.append(verdict(pd.DataFrame(sets)))
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in out[-1].items()), flush=True)
    pd.DataFrame(rows).to_csv(results("classes_sets.csv"), index=False)
    pd.DataFrame(out).to_csv(results("classes.csv"), index=False)
    columns = ["star", "type", "redshift", "colour_difference", "power"]
    power = pd.concat(power)[columns] if power else pd.DataFrame(columns=columns)
    power.to_csv(results("classes_galaxy_power.csv"), index=False)


if __name__ == "__main__":
    main()
