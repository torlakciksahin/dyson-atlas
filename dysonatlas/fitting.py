"""Fits of a star with an infrared excess: photosphere, colour slope, and one or two blackbodies.

SPHEREx spectra (binned between 1.1 and 5 micron) and the four WISE bands are fitted together. The photosphere is the mean SPHEREx
spectrum of the N comparison stars nearest in temperature, tied to the K-W1 and K-W2 colours of normal dwarfs. One set of N
comparison stars is called a template set; the paper uses N = 6, 8, 10, 12 and 16.

`one_temperature_test` asks whether a second blackbody is needed. The gain is the decrease of chi-squared through the second
blackbody. It is compared with simulated spectra: a single blackbody added to the spectra of the comparison stars, with the errors of the
star and a random colour slope of width 0.03, the width that the fit allows. (Of the widths 0, 0.015 and 0.03 this one came closest to
the nominal false-positive rate for the 1097 control stars with an added blackbody.) A template set rejects a single temperature if the gain
exceeds 9 and fewer than 1 per cent of the simulations reach it. A star needs several temperatures if three of the five sets reject one.
"""
from functools import cached_property

import numpy as np
import pandas as pd

from .bands import GRID, K_WAVELENGTH, K_ZERO_POINT, blackbody
from .config import data

SETS = (6, 8, 10, 12, 16)
MIN_GAIN, MAX_P, MIN_FAILED = 9.0, 0.01, 3
TEMPERATURES = np.geomspace(120, 1700, 30)
OFFSETS = (np.arange(20) + 0.5) / 20 - 0.5  # parts of a step, for simulated swarms with temperatures between the steps
SEPARATION = 4  # smallest distance between two temperatures, in grid steps
EDGES = np.exp(np.arange(np.log(1.1), np.log(5.03), 0.035))
CENTRES = np.sqrt(EDGES[1:] * EDGES[:-1])
SHAPE_GRID = np.exp(np.arange(np.log(1.05), np.log(5.0), 0.025))
SLOPE_SCATTER = 0.03  # colour slope of the simulated stars, in the unit of the slope in the fit
MODEL_ERROR = np.array([0.025, 0.025, 0.04, 0.05, 0.05])  # W1-W4, 10.7 micron
VISIR_WAVE = np.linspace(9.97, 11.31, 9)
WISE = ("w1", "w2", "w3", "w4")


def bandwise(bands, temperature):
    """A blackbody in the SPHEREx bins, the WISE bands and at 10.7 micron, relative to 12 micron."""
    wise = [bands.flux(blackbody(GRID, temperature), b) for b in WISE]
    return np.r_[blackbody(CENTRES, temperature), wise, blackbody(VISIR_WAVE, temperature).mean()] / blackbody(12.0, temperature)


class Reference:
    """The comparison stars: spectra, temperatures and the K-W1 and K-W2 colours of 36 normal dwarfs of 3870 to 6410 K."""

    def __init__(self, bands):
        self.bands = bands
        spectra = pd.read_parquet(data("spherex_reference.parquet"))
        stars = pd.read_parquet(data("reference_stars.parquet")).set_index("source_id")
        self.teff, self.normalised = stars.teff, {}
        for star, g in spectra.groupby("source_id"):
            ratio = g.flux_mjy / blackbody(g.wavelength_um, self.teff[star])
            self.normalised[star] = g.wavelength_um.values, (ratio / ratio[g.wavelength_um.between(1.5, 2.4)].median()).values
        colours = stars.dropna(subset=["k", "w1mpro", "w2mpro"])
        x = (colours.teff.values - 5000) / 1000
        self.k_w1 = self._robust(x, (colours.k - colours.w1mpro).values)
        self.k_w2 = self._robust(x, (colours.k - colours.w2mpro).values)

    @staticmethod
    def _robust(x, y):
        keep = np.ones(len(x), bool)
        for _ in range(5):
            p = np.polyfit(x[keep], y[keep], 2)
            r = y - np.polyval(p, x)
            keep = abs(r) < 2.5 * 1.4826 * np.median(abs(r[keep]))
        return p

    def nearest(self, teff, n):
        return list((self.teff - teff).abs().sort_values(kind="stable").index[:n])

    def shape(self, stars):
        w = np.concatenate([self.normalised[s][0] for s in stars])
        r = np.concatenate([self.normalised[s][1] for s in stars])
        near = [abs(np.log(w / x)) < 0.03 for x in SHAPE_GRID]
        o = np.array([np.median(r[k]) if k.sum() > 2 else np.nan for k in near])
        ok = np.isfinite(o)
        return np.interp(CENTRES, SHAPE_GRID[ok], o[ok])

    def departure(self, star, shape):
        """The spectrum of one comparison star divided by the mean shape."""
        w, r = self.normalised[star]
        ratio = r / np.interp(w, CENTRES, shape)
        near = [abs(np.log(w / x)) < 0.05 for x in CENTRES]
        return np.array([np.median(ratio[k]) if k.sum() > 1 else 1.0 for k in near])

    def template(self, teff, stars):
        """Star in the SPHEREx bins and in the five broad bands, with the colours of normal dwarfs."""
        z = (np.clip(teff, 3850, 6450) - 5000) / 1000
        want = np.polyval(self.k_w1, z), np.polyval(self.k_w2, z)
        raw = blackbody(CENTRES, np.clip(teff, 3900, 6900)) * self.shape(stars)
        k0 = np.interp(K_WAVELENGTH, CENTRES, raw) / K_ZERO_POINT
        have = []
        for b in ("w1", "w2"):
            r = self.bands.response[b]
            f = (np.interp(GRID, CENTRES, raw * CENTRES**2) / GRID**2 * r).sum() / r.sum()
            have.append(2.5 * np.log10(f / self.bands.zero_point[b] / k0))
        d1, d2 = want[0] - have[0], want[1] - have[1]
        star = raw * 10 ** (0.4 * np.interp(np.log(CENTRES), np.log([1.0, 2.25, 3.35, 4.6, 5.1]), [0, 0, d1, d2, d2]))
        k0 = np.interp(K_WAVELENGTH, CENTRES, star) / K_ZERO_POINT
        red = 0.06  # K-W3 and K-W4 of normal dwarfs
        colour = dict(w1=want[0], w2=want[1], w3=red, w4=red)
        broad = [k0 * self.bands.zero_point[b] * 10 ** (0.4 * colour[b]) for b in WISE]
        # a star is as steep as Vega, whose flux at 11.56 micron is 29.045 Jy (31.674 Jy holds for a flat spectrum)
        broad.append(k0 * 29045.0 * 10 ** (0.4 * red) * (11.56 / 10.64) ** 2)
        return star, np.array(broad)


class Fitter:
    """All fits of one star with one template. The designs do not depend on the data, so many spectra are fitted at once."""

    def __init__(self, star, broad, error, scale, bodies, use):
        s = np.r_[star, broad]
        tilt = np.r_[np.log(CENTRES / 2.0), 0.6 * np.ones(5)]
        self.error = np.hypot(error, np.r_[0 * CENTRES, MODEL_ERROR] * scale * s)
        self.use = use & (self.error > 0)
        base = np.c_[s, scale * tilt * s]
        n = len(bodies)
        self.none = self._design(base, [])
        self.one = [self._design(base, [bodies[i]]) for i in range(n)]
        self.pairs = [(i, j) for i in range(n) for j in range(i + SEPARATION, n)]
        self.two = [self._design(base, [bodies[i], bodies[j]]) for i, j in self.pairs]

    def _design(self, base, extra):
        a = np.c_[base, np.array(extra).T] if extra else base
        a = np.r_[a[self.use] / self.error[self.use][:, None], [np.r_[0, 1 / 0.03, np.zeros(len(extra))]]]
        q, r = np.linalg.qr(a)
        return q, np.linalg.inv(r)

    def __call__(self, spectra):
        """chi-squared without a blackbody, with one and with two; the two-temperature model includes the first."""
        y = np.atleast_2d(spectra)[:, self.use] / self.error[self.use]
        y = np.c_[y, np.zeros(len(y))]
        total = (y**2).sum(1)

        def solve(design, extra):
            q, r_inv = design
            c = y @ q
            coef = c @ r_inv.T
            chi2 = total - (c**2).sum(1)
            return np.where((coef[:, 2:] > 0).all(1), chi2, np.inf) if extra else chi2, coef

        chi0, coef0 = solve(self.none, False)
        chi1, t1, coef1 = chi0.copy(), np.full(len(y), -1), np.c_[coef0, np.zeros(len(y))]
        for i, d in enumerate(self.one):
            c, k = solve(d, True)
            better = c < chi1
            chi1, t1 = np.where(better, c, chi1), np.where(better, i, t1)
            coef1[better] = k[better]
        chi2, t2, coef2 = chi1.copy(), np.full(len(y), -1), np.zeros((len(y), 4))
        for i, d in enumerate(self.two):
            c, k = solve(d, True)
            better = c < chi2
            chi2, t2 = np.where(better, c, chi2), np.where(better, i, t2)
            coef2[better] = k[better]
        return dict(chi0=chi0, chi1=chi1, t1=t1, coef1=coef1, chi2=chi2, t2=t2, coef2=coef2, gain=chi1 - chi2)


def sound(visits, star):
    """False for single measurements far from all others at similar wavelengths (within 10 per cent): more than
    20 per cent and more than five times their error and the scatter. A bin with two visits cannot show this by itself."""
    x, z = np.log(visits.wavelength_um.values), visits.flux_mjy.values / np.interp(visits.wavelength_um, CENTRES, star)
    dz, ok = visits.error_mjy.values / np.interp(visits.wavelength_um, CENTRES, star), np.ones(len(z), bool)
    for i in range(len(z)):
        near = abs(x - x[i]) < 0.1
        near[i] = False
        if near.sum() >= 5:
            m = np.median(z[near])
            spread = 1.4826 * np.median(abs(z[near] - m))
            ok[i] = abs(z[i] - m) <= max(0.2 * abs(m), 5 * dz[i], 5 * spread)
    return ok


def bin_spectrum(visits, star):
    """Robust means of the visits in the SPHEREx bins."""
    visits = visits[sound(visits, star)]
    y, e = np.full(len(CENTRES), np.nan), np.full(len(CENTRES), np.nan)
    w, f, s = visits.wavelength_um.values, visits.flux_mjy.values, visits.error_mjy.values
    for i, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        k = (w >= a) & (w < b)
        if k.sum() < 2:
            continue
        model = np.interp(w[k], CENTRES, star)
        z, dz = f[k] / model, s[k] / model
        m = np.median(z)
        good = abs(z - m) < 4 * max(1.4826 * np.median(abs(z - m)), 0.01 * m)
        z, dz = z[good], np.maximum(dz[good], 0.012 * m)
        weight = 1 / dz**2
        m = (z * weight).sum() / weight.sum()
        scatter = z.std(ddof=1) / len(z) ** 0.5 if len(z) > 2 else 0
        y[i], e[i] = m * star[i], np.hypot(max(weight.sum() ** -0.5, scatter), 0.012 * m) * star[i]
    return y, e


class Star:
    """The data of one star, prepared for each template set."""

    def __init__(self, visits, row, reference, bands):
        self.reference, self.bands, self.visits = reference, bands, len(visits)
        self.teff_assumed = bool(row.teff != row.teff)  # no temperature was measured; every result of such a star says so
        self.teff = 5800.0 if self.teff_assumed else row.teff
        self.bodies, self.bands = np.array([self.body(t) for t in TEMPERATURES]), bands
        self.sets = {n: self._prepare(n, visits, row) for n in SETS}

    def body(self, temperature):
        """The light of a blackbody as the instruments see it."""
        return bandwise(self.bands, temperature)

    def _prepare(self, n, visits, row):
        stars = self.reference.nearest(self.teff, n)
        shape = self.reference.shape(stars)
        star, broad = self.reference.template(self.teff, stars)
        y, e = bin_spectrum(visits, star)
        short = (CENTRES > 1.2) & (CENTRES < 2.0)
        scale = np.nanmedian((y / star)[short]) if np.isfinite(y[short]).any() else np.nan
        if not np.isfinite(scale):
            scale = K_ZERO_POINT * 10 ** (-0.4 * row.k) / np.interp(K_WAVELENGTH, CENTRES, star)
        flux = np.array([self.bands.zero_point[b] * 10 ** (-0.4 * row[b + "mpro"]) for b in WISE])
        sigma = np.array([row[b + "sigmpro"] if row[b + "sigmpro"] == row[b + "sigmpro"] else 0.3 for b in WISE])
        error = np.hypot(flux * sigma / 1.0857, flux * np.array([0.02, 0.02, 0.045, 0.057]))
        for b, j in (("w3", 2), ("w4", 3)):
            if not row[b + "sigmpro"] > 0:  # the magnitude is an upper limit
                sn = max(np.nan_to_num(row[b + "snr"]), 0)
                error[j] = flux[j] / max(2 + sn, 2)
                flux[j] = sn * error[j]
        y = np.r_[y, flux, np.nan]  # the last band, VISIR at 10.7 micron, is not used in the fit
        e = np.r_[e, error, 1.0]
        departures = np.array([self.reference.departure(s, shape) for s in stars])
        fitter = Fitter(star, broad, e, scale, self.bodies, np.isfinite(y) & np.isfinite(e))
        return dict(y=y, e=np.where(np.isfinite(e), e, 0), star=star, broad=broad, scale=scale, departures=departures, fit=fitter)

    @cached_property
    def between(self):
        """The blackbodies at temperatures between the steps of the grid: 20 offsets within half a step on either side."""
        step = np.log(TEMPERATURES[1] / TEMPERATURES[0])
        return np.array([[self.body(t * np.exp(u * step)) for t in TEMPERATURES] for u in OFFSETS])

    def finer(self, n, spectrum, *places):
        """The fit with one or two blackbodies between the steps of the grid, near these places of it: chi-squared, brightness of the star,
        the blackbodies in units of the data, and the same blackbodies at 20 offsets within half a step on either side.
        The best temperature is searched in quarter steps and then in sixteenths of a step (0.6 per cent). The share of simulated swarms
        that look like a galaxy can change by a factor of two within a quarter of a step."""
        step, s = np.log(TEMPERATURES[1] / TEMPERATURES[0]), self.sets[n]
        fit, star = s["fit"], np.r_[s["star"], s["broad"]]
        base = np.c_[star, s["scale"] * np.r_[np.log(CENTRES / 2.0), 0.6 * np.ones(5)] * star]
        y, best, middle = np.r_[spectrum[fit.use] / fit.error[fit.use], 0], (np.inf,), TEMPERATURES[list(places)]
        for part in (4, 16):
            near = [[t * np.exp(u * step) for u in np.arange(-4, 5) / part] for t in middle]
            shapes = [[self.body(t) for t in row] for row in near]
            for choice in np.ndindex(*[len(row) for row in near]):
                q, r_inv = fit._design(base, [row[i] for row, i in zip(shapes, choice)])
                c = q.T @ y
                coef, chi2 = r_inv @ c, y @ y - c @ c
                if (coef[2:] > 0).all() and chi2 < best[0]:
                    best = chi2, coef, [row[i] for row, i in zip(near, choice)], [row[i] for row, i in zip(shapes, choice)]
            middle = best[2]
        chi2, coef, centres, bodies = best
        order = np.random.default_rng(n).permutation(len(OFFSETS))
        around = sum(a * np.array([self.body(t * np.exp(u * step)) for u in (OFFSETS if k == 0 else OFFSETS[order])]) for k, (a, t) in enumerate(zip(coef[2:], centres)))
        return chi2, coef[0], sum(a * body for a, body in zip(coef[2:], bodies)), around

    def simulate(self, n, coef, body, count, rng, extra=0.0):
        """Spectra of comparison stars with one blackbody (and optionally another component), a random slope and the errors of this star."""
        s = self.sets[n]
        stretch = np.sqrt((n + 1) / (n - 1))  # a star outside the set departs more from its mean than its members do
        shape = 1 + stretch * (s["departures"][np.arange(count) % n] - 1)
        broad = s["broad"] * (1 + rng.normal(size=(count, 5)) * MODEL_ERROR)
        model = coef[0] * np.c_[s["star"] * shape, broad] + coef[2] * self.bodies[body] + extra
        model = model + rng.normal(size=model.shape) * s["e"]
        slope = s["scale"] * np.r_[s["star"] * np.log(CENTRES / 2.0), 0.6 * s["broad"]]
        return model + rng.normal(0, SLOPE_SCATTER, count)[:, None] * slope


def one_temperature_test(name, star, count=2000, seed=3):
    """Is one blackbody enough? One row for each template set."""
    rng, rows = np.random.default_rng(seed), []
    for n in SETS:
        s = star.sets[n]
        r = s["fit"](np.nan_to_num(s["y"]))
        body = max(int(r["t1"][0]), 0)
        sim = s["fit"](star.simulate(n, r["coef1"][0], body, count, rng))["gain"]
        gain = r["gain"][0]
        p = (1 + (sim >= gain - 1e-9).sum()) / (1 + count)
        pair = s["fit"].pairs[r["t2"][0]] if r["t2"][0] >= 0 else None
        rows.append(dict(
            star=name, n_reference=n, visits=star.visits, teff=star.teff, teff_assumed=star.teff_assumed, T_one=TEMPERATURES[body], chi2_one=r["chi1"][0],
            T_cool=TEMPERATURES[pair[0]] if pair else np.nan, T_warm=TEMPERATURES[pair[1]] if pair else np.nan,
            chi2_two=r["chi2"][0], n_points=int(s["fit"].use.sum()), gain=gain, gain_95_simulated=np.percentile(sim, 95),
            gain_99_simulated=np.percentile(sim, 99), p=p, fails=bool(gain > MIN_GAIN and p < MAX_P)))
    return rows
