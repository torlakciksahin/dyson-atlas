"""The two pipelines that measured the SEDs of the vetting sample, run again for the unexplained sources.

Primary pipeline: the model of dysonatlas.fitting and dysonatlas.classes. The extinction of a three-dimensional map lies in front of the star and
of its excess (law of Cardelli, Clayton & Mathis 1989), and normal hot stars are added to the comparison stars. Second pipeline:
dysonatlas.second_pipeline, which shares no code with it.

data/status holds the results of the long runs with 20,000 simulations, from which the vetting outcome follows. This step repeats them with fewer
simulations and reports every class that differs.

    python -m dysonatlas.pipelines [--stars NAME ...] [--count 2000] [--processes 8]

Output: primary_pipeline.csv (one row for each star, treatment of the WISE errors and template set), second_pipeline.csv and
pipeline_check.csv (both beside the long runs).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from . import second_pipeline
from .bands import GRID, K_WAVELENGTH, K_ZERO_POINT, Bands, blackbody
from .classes import W3, classify, faint_enough
from .config import data, earlier, results
from .fitting import CENTRES, VISIR_WAVE, WISE, Reference, Star
from .status import class_of, class_second

COOL_LIMIT, HOT_LIMIT = 6450.0, 13500.0
COLOUR_WAVE = dict(w1=3.35, w2=4.6, w3=11.56, w4=22.1)
TREATMENTS = {"map": False, "wide": True}  # errors of the catalogue, errors enlarged by the scatter that NEOWISE saw


def extinction(wavelength):
    """A(wavelength)/A(V) of Cardelli, Clayton & Mathis (1989) for R = 3.1 and wavelengths above 0.3 micron."""
    x = 1 / np.asarray(wavelength, float)
    y = x - 1.82
    a = np.where(x < 1.1, 0.574 * x**1.61, 1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4 + 0.01979 * y**5 - 0.7753 * y**6 + 0.32999 * y**7)
    b = np.where(x < 1.1, -0.527 * x**1.61, 1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4 - 0.62251 * y**5 + 5.3026 * y**6 - 2.09002 * y**7)
    return a + b / 3.1


class Comparison(Reference):
    """Comparison stars of 3870 to 13500 K without their own extinction. The template carries the extinction of the star."""

    def __init__(self, bands, a0, without=None):
        self.bands, self.a0 = bands, a0
        visits = pd.read_parquet(data("status/comparison_visits.parquet"))
        stars = pd.read_parquet(data("status/comparison_stars.parquet")).set_index("source_id")
        stars, self.normalised = stars[stars.index != without], {}
        self.teff = stars.teff
        for s, g in visits[visits.source_id.isin(stars.index)].groupby("source_id"):
            r = g.flux_mjy / blackbody(g.wavelength_um, self.teff[s]) / 10 ** (-0.4 * stars.col[s] * extinction(g.wavelength_um.values))
            self.normalised[s] = g.wavelength_um.values, (r / r[g.wavelength_um.between(1.5, 2.4)].median()).values
        self.teff = self.teff[self.teff.index.isin(self.normalised)]
        hot = pd.read_parquet(data("status/hot_star_colours.parquet"))
        x = (hot.teff.clip(COOL_LIMIT, HOT_LIMIT).values - 9000) / 1000
        self.hot = {b: self._robust(x, (hot.k_m_2mass - hot[b + "mpro"] - hot.col * (extinction(K_WAVELENGTH) - extinction(COLOUR_WAVE[b]))).values) for b in WISE}
        cool = pd.read_parquet(data("reference_stars.parquet")).dropna(subset=["k", "w1mpro", "w2mpro"])
        x = (cool.teff.values - 5000) / 1000
        self.cool = {b: self._robust(x, (cool.k - cool[b + "mpro"]).values) for b in ("w1", "w2")}

    def template(self, teff, stars):
        t = float(np.clip(teff, 3900, HOT_LIMIT))
        want = {b: np.polyval(self.hot[b], (max(t, COOL_LIMIT) - 9000) / 1000) for b in WISE}
        if t < COOL_LIMIT:
            z = (np.clip(t, 3850, COOL_LIMIT) - 5000) / 1000
            want.update(w1=np.polyval(self.cool["w1"], z), w2=np.polyval(self.cool["w2"], z), w3=0.06, w4=0.06)
        raw = blackbody(CENTRES, t) * self.shape(stars)
        k0 = np.interp(K_WAVELENGTH, CENTRES, raw) / K_ZERO_POINT
        d1, d2 = (want[b] - 2.5 * np.log10(self.bands.flux(np.interp(GRID, CENTRES, raw * CENTRES**2) / GRID**2, b) / self.bands.zero_point[b] / k0) for b in ("w1", "w2"))
        star = raw * 10 ** (0.4 * np.interp(np.log(CENTRES), np.log([1.0, 2.25, 3.35, 4.6, 5.1]), [0, 0, d1, d2, d2]))
        k0 = np.interp(K_WAVELENGTH, CENTRES, star) / K_ZERO_POINT
        dim = lambda w: 10 ** (-0.4 * self.a0 * extinction(w))
        broad = [k0 * self.bands.zero_point[b] * 10 ** (0.4 * want[b]) * dim(COLOUR_WAVE[b]) for b in WISE]
        broad.append(k0 * 29045.0 * 10 ** (0.4 * want["w3"]) * (11.56 / 10.64) ** 2 * dim(10.64))
        return star * dim(CENTRES), np.array(broad)


class Reddened(Star):
    """A star whose excess lies behind the same interstellar dust as the star itself."""

    def __init__(self, visits, row, reference, bands, a0):
        self.dim = [10 ** (-0.4 * a0 * extinction(w)) for w in (CENTRES, GRID, VISIR_WAVE)]
        super().__init__(visits, row, reference, bands)

    def body(self, temperature):
        wise = [self.bands.flux(blackbody(GRID, temperature) * self.dim[1], b) for b in WISE]
        return np.r_[blackbody(CENTRES, temperature) * self.dim[0], wise, (blackbody(VISIR_WAVE, temperature) * self.dim[2]).mean()] / blackbody(12.0, temperature)


def enlarge(row, scatter):
    """WISE errors with the scatter of the star at 3.4 and 4.6 micron added; the second value is used for the two long bands too."""
    row = row.copy()
    for b, x in zip(WISE, (scatter.w1_scatter, *[scatter.w2_scatter] * 3)):
        row[b + "sigmpro"] = np.hypot(row[b + "sigmpro"], x)
    return row


@lru_cache(maxsize=1)
def tables():
    status = lambda n: pd.read_csv(data(f"status/{n}.csv"), dtype={"source_id": "int64"}).set_index("star")
    return status("stars"), pd.read_parquet(data("status/photometry.parquet")).set_index("source_id"), status("surplus12"), pd.read_parquet(data("galaxy_spectra.parquet")).sort_values(["name", "z"], kind="stable")


def make(star, treatment="map"):
    """The data of one star of data/status, ready for all fits, and its photometry."""
    stars, light, scatter, galaxies = tables()
    s = stars.loc[star]
    row = light.loc[s.source_id].copy()
    row["teff"] = s.teff
    if TREATMENTS[treatment]:
        row = enlarge(row, scatter.loc[star])
    visits = pd.read_parquet(data("status/spherex_visits.parquet"), filters=[("source_id", "==", int(s.source_id))])
    bands = Bands()
    return Reddened(visits, row, Comparison(bands, s.A0, without=s.source_id), bands, s.A0), row


def surplus_gain(s):
    """Fit of the star with any mixture of blackbodies, and the gain of a free component at 12 micron, in the square root of chi-squared."""
    x, fit = s
    star = np.r_[x["star"], x["broad"]]
    slope = x["scale"] * np.r_[np.log(CENTRES / 2.0), 0.6 * np.ones(5)] * star
    a = np.c_[star, slope, x["bodies"].T, -slope]
    prior = np.zeros(a.shape[1])
    prior[1], prior[-1] = 1 / 0.03, -1 / 0.03
    d = np.r_[a[fit.use] / fit.error[fit.use][:, None], prior[None]]
    extra = np.zeros(len(d))
    extra[(np.flatnonzero(fit.use) == W3).argmax()] = 1.0

    def gain(y):
        b = np.r_[np.nan_to_num(y)[fit.use] / fit.error[fit.use], 0]
        z, c = nnls(d, b, maxiter=5000)
        return np.sqrt(max(c**2 - nnls(np.c_[d, extra], b, maxiter=5000)[1] ** 2, 0)), z
    return gain, a


def surplus_12(star, count, seed=14):
    """Share of simulated stars without an excess at 12 micron that show a gain as large; median of the five sets."""
    rng, p = np.random.default_rng(seed), []
    for n, x in star.sets.items():
        gain, a = surplus_gain((dict(x, bodies=star.bodies), x["fit"]))
        first, z = gain(x["y"])
        sim = star.simulate(n, np.r_[z[0], z[1] - z[-1], 0.0], 0, count, rng, extra=a[:, 2:-1] @ z[2:-1])
        p.append((1 + sum(gain(y)[0] >= first - 1e-4 for y in sim)) / (1 + count))  # gains that differ only by rounding are equal
    return float(np.median(p))


def primary(job):
    star, treatment, count = job
    s, row = make(star, treatment)
    table = tables()[3]
    x = s.sets[10]
    faint = faint_enough(table, max(np.nan_to_num(x["y"][W3]) - x["broad"][2] * x["scale"], 0), row.rp)
    k = [f"f{i}" for i in range(len(CENTRES) + 5)]
    galaxies = (table[k].values[faint], table.name.values[faint], table.z.values[faint]) if treatment == "map" else (np.zeros((1, len(k))), np.array(["none"]), np.zeros(1))
    rows, _ = classify(star, s, galaxies, count, galaxy_count=count)
    p = surplus_12(s, max(count // 10, 100))
    return pd.DataFrame(rows).assign(mode=treatment, p_12=p)


def second(job):
    star, treatment, count = job
    return second_pipeline.measure(star, TREATMENTS[treatment], count)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--stars", nargs="*", help="default: the unexplained stars of status.csv")
    a.add_argument("--count", type=int, default=2000)
    a.add_argument("--processes", type=int, default=8)
    a = a.parse_args(argv)
    if not a.stars:
        d = pd.read_csv(earlier("status.csv"))
        a.stars = list(d.star[(d.group == "star") & (d.status == "unexplained")])
    jobs = [(s, t, a.count) for s in a.stars for t in TREATMENTS]
    with ProcessPoolExecutor(a.processes) as pool:
        sets, other = pd.concat(pool.map(primary, jobs)), pd.DataFrame(pool.map(second, jobs))
    sets.to_csv(results("primary_pipeline.csv"), index=False)
    other.to_csv(results("second_pipeline.csv"), index=False)
    long = pd.read_csv(data("status/class_sets.csv"))
    long2 = pd.read_csv(data("status/class_second.csv")).query("mode == 'map'").set_index("star")
    surplus = pd.read_csv(data("status/surplus12.csv")).set_index("star")
    rows = []
    for s, t, _ in jobs:
        x, old, o = sets[(sets.star == s) & (sets["mode"] == t)], long[(long.star == s) & (long["mode"] == t)], other[(other.star == s) & (other.treatment == t)].iloc[0]
        galaxy = lambda d: int(((d.galaxy_gain > 9) & (d.galaxy_p < 0.01)).sum())
        end = "_enlarged" if TREATMENTS[t] else ""
        rows.append(dict(star=s, treatment=t, class_primary=class_of(x), class_primary_long=class_of(old), galaxy_sets=galaxy(x), galaxy_sets_long=galaxy(old), p_12_primary=x.p_12.iloc[0], p_12_primary_long=surplus["first_p" + end][s],
                         class_second=o["class"], class_second_long=class_second(*long2.loc[s, ["gain", "p_gain", "p_two"]]) if t == "map" and s in long2.index else "", sigma_12_second=o.sigma_12, sigma_12_second_long=surplus["second_sigma" + end][s]))
    out = pd.DataFrame(rows)
    out.to_csv(results("pipeline_check.csv"), index=False)
    print(out.round(4).to_string(index=False))
    other_class = out[(out.class_primary != out.class_primary_long) | ((out.class_second_long != "") & (out.class_second != out.class_second_long))]
    print("classes that differ from the long runs:", "; ".join(f"{r.star} ({r.treatment})" for r in other_class.itertuples()) or "none")


if __name__ == "__main__":
    main()
