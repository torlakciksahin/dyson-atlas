"""The second pipeline for the SEDs of the vetting sample, written independently of the primary one.

What it does differently: the extinction law of Gordon et al. (2023); the shape of the photosphere comes straight from twelve comparison stars and
is not bent to their colours; the scatter between these stars enters the fit as a covariance; the temperatures lie on another
grid; the WISE bands are integrated separately; the light above every sum of blackbodies at 12 micron is the gain of a free component there.
Only the input tables are the same.

    from dysonatlas.second_pipeline import measure
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .config import data
from .status import class_second

EDGES = np.geomspace(1.1, 5.03, 42)
CENTRES = np.sqrt(EDGES[1:] * EDGES[:-1])
N = len(CENTRES)
TEMPERATURES = np.geomspace(110, 1750, 48)
WAVE = np.array([3.35, 4.6, 11.56, 22.1])
W4_SHIFT = 1.033
ZERO = np.array([309540.0, 171787.0, 31674.0, 8363.0 / W4_SHIFT**2])
BANDS = ("w1", "w2", "w3", "w4")


def planck(w, t):
    return w**-3.0 / np.expm1(np.minimum(14387.77 / (w * t), 600))


class Inputs:
    def __init__(self):
        e = pd.read_csv(data("status/extinction_second.csv"))
        self.extinction = lambda w: np.interp(w, e.wavelength_um, e.a_over_av)
        self.response = []
        for b in range(1, 5):
            w, r = np.loadtxt(data(f"wise_response/RSR-W{b}.txt"), usecols=(0, 1)).T
            k = np.isfinite(r) & (w > 0) & (r > 1e-6)
            w, r = w[k] * (W4_SHIFT if b == 4 else 1), r[k]
            self.response.append((w, r, np.trapezoid(r / w, w)))
        self.bodies = np.array([np.r_[planck(CENTRES, t), self.wise(lambda w: planck(w, t))] / planck(12.0, t) for t in TEMPERATURES])
        self.dim = np.array([self.extinction(x) for x in WAVE])
        self.stars = pd.read_csv(data("status/stars.csv"), dtype={"source_id": "int64"}).set_index("star")
        self.light = pd.read_parquet(data("status/photometry.parquet")).set_index("source_id")
        self.scatter = pd.read_csv(data("status/surplus12.csv")).set_index("star")
        self.reference, visits = pd.read_parquet(data("status/comparison_stars.parquet")).set_index("source_id"), pd.read_parquet(data("status/comparison_visits.parquet"))
        self.shape = {}
        for i, q in visits.groupby("source_id"):
            w = q.wavelength_um.values
            o, _ = binned(w, q.flux_mjy.values / planck(w, self.reference.teff[i]) * 10 ** (0.4 * self.reference.col[i] * self.extinction(w)))
            o = o / np.nanmedian(o[(CENTRES > 1.5) & (CENTRES < 2.4)])
            ok = np.isfinite(o)
            self.shape[i] = np.interp(CENTRES, CENTRES[ok], o[ok])
        self._colours()

    def wise(self, spectrum):
        return np.array([np.trapezoid(spectrum(w) * r / w, w) / s for w, r, s in self.response])

    def _colours(self):
        """K - W1 ... K - W4 of normal stars against temperature."""
        p = pd.read_parquet(data("status/hot_star_colours.parquet"))
        p, cool = p[p.w3snr > 7], pd.read_parquet(data("reference_stars.parquet")).dropna()
        self.hot_t, k = np.array([6500, 6900, 7400, 8000, 9000, 10500, 13000]), float(self.extinction(2.159))
        self.hot = []
        for j, b in enumerate(BANDS):
            q = p if j < 3 else p[p.w4snr > 5]
            y = q.k_m_2mass - q[b + "mpro"] - q.col * (k - self.dim[j])
            self.hot.append([np.median(y[abs(np.log(q.teff / t)) < 0.06]) for t in self.hot_t])
        self.cool = [np.polyfit(cool.teff, cool.k - cool[b + "mpro"], 2) for b in ("w1", "w2")]

    def colour(self, t):
        h = np.array([np.interp(t, self.hot_t, x) for x in self.hot])
        h[3] = h[2]
        if t >= 6500:
            return h
        return np.array([*(np.polyval(p, np.clip(t, 3870, 6400)) for p in self.cool), 0.06, 0.06])


def binned(w, y, e=None):
    """Means of the visits in each bin, without outliers, and their errors."""
    o, s = np.full(N, np.nan), np.full(N, np.nan)
    for i in range(N):
        k = (w >= EDGES[i]) & (w < EDGES[i + 1])
        if k.sum() < 2:
            continue
        z = y[k]
        m = np.median(z)
        good = abs(z - m) < 4 * max(1.4826 * np.median(abs(z - m)), 0.01 * abs(m))
        z = z[good]
        if e is None:
            o[i] = z.mean()
            continue
        weight = 1 / np.maximum(e[k][good], 0.012 * abs(m)) ** 2
        o[i] = (z * weight).sum() / weight.sum()
        s[i] = np.hypot(max(weight.sum() ** -0.5, z.std(ddof=1) / len(z) ** 0.5 if len(z) > 2 else 0), 0.012 * abs(o[i]))
    return o, s


@lru_cache(maxsize=1)
def inputs():
    return Inputs()


class Fit:
    """Star, one or two blackbodies and any mixture, in units of the errors."""

    def __init__(self, star, enlarged=False, neighbours=12):
        d = inputs()
        r = d.stars.loc[star]
        i, t, a0, light = int(r.source_id), r.teff, r.A0, d.light.loc[int(r.source_id)]
        q = pd.read_parquet(data("status/spherex_visits.parquet"), filters=[("source_id", "==", i)])
        w = q.wavelength_um.values
        clear = 10 ** (0.4 * a0 * d.extinction(w))
        near = (d.reference.teff[d.reference.index != i] - t).abs().sort_values().index[:neighbours]
        shapes = np.array([d.shape[k] for k in near])
        shape = np.median(shapes, 0)
        model = planck(CENTRES, t) * shape
        base = np.interp(w, CENTRES, model)
        y, e = binned(w, q.flux_mjy.values * clear / base, q.error_mjy.values * clear / base)
        model = model * np.nanmedian(y[(CENTRES > 1.2) & (CENTRES < 2.2)])
        y, e = y * planck(CENTRES, t) * shape, e * planck(CENTRES, t) * shape
        broad = np.interp(2.159, CENTRES, model) / 666800.0 * ZERO * 10 ** (0.4 * d.colour(t))
        flux = ZERO * 10 ** (-0.4 * (light[[b + "mpro" for b in BANDS]].values.astype(float) - a0 * d.dim))
        sigma = light[[b + "sigmpro" for b in BANDS]].values.astype(float)
        error = np.hypot(flux * np.where(np.isfinite(sigma), sigma, 0.3) / 1.0857, flux * np.array([0.02, 0.02, 0.045, 0.057]))
        for j in (2, 3):
            if not sigma[j] > 0:  # an upper limit
                sn = max(np.nan_to_num(light[f"w{j + 1}snr"]), 0)
                error[j] = flux[j] / max(2 + sn, 2)
                flux[j] = sn * error[j]
        if enlarged:
            x = d.scatter.loc[star]
            error = np.hypot(error, flux * np.array([x.w1_scatter, *[x.w2_scatter] * 3]) / 1.0857)
        error = np.hypot(error, broad * np.array([0.025, 0.025, 0.04, 0.05]))
        y, e, s = np.r_[y, flux], np.r_[e, error], np.r_[model, broad]
        use = np.isfinite(y) & np.isfinite(e)
        v = np.diag(np.where(use, e**2, 1.0))
        between = np.c_[(shapes / shape - 1) * model, np.zeros((neighbours, 4))]
        tilt = np.r_[np.log(CENTRES / 2), 0.6 * np.ones(4)] * s
        v = v + (1 + 1 / neighbours) / (neighbours - 1) * between.T @ between + 0.03**2 * np.outer(tilt, tilt)
        root = np.linalg.inv(np.linalg.cholesky(v[np.ix_(use, use)]))
        self.points, self.y, self.star, self.bodies = int(use.sum()), root @ y[use], root @ s[use], root @ d.bodies[:, use].T
        self.at_12 = root @ np.eye(N + 4)[N + 2][use]
        g = len(TEMPERATURES)
        self.pairs = [(i, j) for i in range(g) for j in range(i + 4, g)]
        self.single = [np.linalg.qr(np.c_[self.star, self.bodies[:, i]]) for i in range(g)]
        self.double = [np.linalg.qr(np.c_[self.star, self.bodies[:, i], self.bodies[:, j]]) for i, j in self.pairs]
        self.single, self.double = ((np.array([q for q, _ in x]), np.array([np.linalg.inv(r) for _, r in x])) for x in (self.single, self.double))

    @staticmethod
    def best(y, qr):
        """Smallest chi-squared with positive blackbodies, its place and its coefficients, for many spectra."""
        q, r = qr
        chi2, place, coef = np.empty(len(y)), np.empty(len(y), int), np.empty((len(y), r.shape[-1]))
        for a in range(0, len(y), 50):
            part = y[a:a + 50]
            c = np.einsum("gmk,sm->sgk", q, part)
            x = np.einsum("gkl,sgl->sgk", r, c)
            z = np.where((x[..., 1:] > 0).all(-1), (part**2).sum(1)[:, None] - (c**2).sum(2), np.inf)
            k, n = z.argmin(1), np.arange(len(part))
            chi2[a:a + 50], place[a:a + 50], coef[a:a + 50] = z[n, k], k, x[n, k]
        return chi2, place, coef

    def one_or_two(self, y):
        return np.minimum(self.best(y, self.single)[0], self.best(y, self.double)[0])


def measure(star, enlarged=False, count=600, seed=1):
    """Class and light at 12 micron of one star. `enlarged` adds the scatter that NEOWISE saw to the WISE errors."""
    s, rng = Fit(star, enlarged), np.random.default_rng(seed)
    y = s.y[None]
    one, i, a = s.best(y, s.single)
    two, j, b = s.best(y, s.double)
    chi2 = min(one[0], two[0])
    out = dict(star=star, treatment="wide" if enlarged else "map", n_points=s.points, chi2_one=one[0], chi2_two=chi2, gain=one[0] - chi2 if np.isfinite(one[0]) else np.nan)
    if np.isfinite(one[0]):
        sim = a[0] @ np.c_[s.star, s.bodies[:, i[0]]].T + rng.normal(size=(count, s.points))
        single = s.best(sim, s.single)[0]
        out["p_gain"] = (1 + (single - np.minimum(single, s.best(sim, s.double)[0]) >= out["gain"]).sum()) / (1 + count)
    else:
        out["p_gain"] = np.nan
    out["p_two"] = np.nan
    if np.isfinite(two[0]):
        c, d = s.pairs[j[0]]
        sim = b[0] @ np.c_[s.star, s.bodies[:, c], s.bodies[:, d]].T + rng.normal(size=(count, s.points))
        out["p_two"] = (1 + (s.one_or_two(sim) >= chi2).sum()) / (1 + count)
    mixture = np.c_[s.star, s.bodies]
    free, r = nnls(mixture, s.y, maxiter=5000)
    out["sigma_12"] = np.sqrt(max(r**2 - nnls(np.c_[mixture, s.at_12], s.y, maxiter=5000)[1] ** 2, 0))
    return out | {"class": class_second(out["gain"], out["p_gain"], out["p_two"])}
