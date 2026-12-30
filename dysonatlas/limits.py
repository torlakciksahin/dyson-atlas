"""Upper limits (95 per cent) on the share of stars with a partial Dyson sphere.

The swarm is the same everywhere: it has one temperature T, covers the star evenly, does
not change with time, and radiates all the light that it intercepts. If it intercepts the
share c, the visible light falls to 1-c and ratio = infrared/visible light = c/(1-c).
A ratio of 0.1 is therefore a share of 0.091. Samples and what counts as a swarm:

  far    15.9 million main-sequence stars (3 < M_G < 9 as seen, M_G < 4.4 (BP-RP) + 4.5) at
         300-1500 pc and |b| > 20 deg, outside young regions, with parallax > 10 sigma,
         RUWE < 1.4, an AllWISE source within 3 arcsec and no AllWISE artefact flag.
         Swarms of 150-500 K that intercept at least the stated share and at most 70 per cent.
  near   3.2 million stars of any type within 300 pc and |b| >= 20 deg, with BP and RP, parallax
         > 10 sigma, reliable astrometry and an AllWISE source. Swarms with at least the stated ratio
         at one of seven temperatures (within a factor 1.2). Artefact flags and youth reject nobody.
  old    stars within 0.75 mag of the main sequence, |b| > 5 deg, parallax > 5 sigma, that move at
         > 120 km/s against a circular orbit, or are > 1 kpc from the plane and move at > 40 km/s.
         Mostly late F to early K. Swarms with at least the stated ratio that reach W3 < 9.5.
  known  483,307 stars with a published age above about 2 Gyr. Swarms of 200-450 K with a
         ratio of at least 0.1 or 0.01.
  other  completely covered stars and white dwarfs, from the numbers of stars in those searches.

limit = (upper limit on the number of swarms among the excesses) / (number of stars searched).
"Searched" is measured: a swarm is added to the photometry of real stars that were drawn at
random (1 in 128) before any infrared selection, and must pass every cut that a real star
passed, including the W3 detection and the position in the image. Tests of single WISE
exposures, spectra or variability reject nobody here, so they cause no loss.

    python -m dysonatlas.limits            all samples (several minutes)
    python -m dysonatlas.limits far near   some of them
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_distribution

from .bands import GRID, ZERO_POINT, Bands, blackbody
from .config import data, results

SAMPLING = 128  # one star in 128 was drawn
BANDS = ("w1", "w2", "w3", "w4")
CONFIDENCE = 0.95
CALIBRATION = np.array([0.03, 0.03, 0.05, 0.06])  # relative error of each band in the survey fit
FIT_TEMPERATURES = np.geomspace(80, 1500, 61)
MAX_CHI2 = 16.0  # a spectrum with one temperature, four bands
MAGNITUDE = 2.5 / np.log(10)


# ---------------------------------------------------------------- statistics
def poisson_upper(n, confidence=CONFIDENCE):
    """Exact upper limit on the expected number when n are seen: 3.00 for 0, 4.74 for 1."""
    return 0.5 * chi2_distribution.ppf(confidence, 2 * (np.asarray(n) + 1))


def quantile(x, density, q=CONFIDENCE):
    """Quantile of a density given on a grid (trapezoidal, so that an empty sample returns 3.00 and not 2.9)."""
    c = np.r_[0, np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(x))]
    return np.interp(q, c / c[-1], x)


def rayleigh(offset, sigma):
    return offset / sigma**2 * np.exp(-(offset**2) / 2 / sigma**2)


# ---------------------------------------------------------------- stars and swarms
class Stars:
    """Photometry of real stars in units of the magnitude zero point (10**(-0.4 m)), and the bare photosphere."""

    def __init__(self, table):
        self.table = table.reset_index(drop=True)
        t, colours = self.table, pd.read_csv(data("limits/star_colours.csv"))
        self.g, self.parallax, self.parallax_error = (t[c].to_numpy(float) for c in ("g", "parallax", "parallax_error"))
        self.bp_rp = t.bp_rp.to_numpy(float)
        self.flux = np.stack([t[b + "_mjy"].to_numpy(float) / ZERO_POINT[b] for b in BANDS], 1)
        self.error = np.stack([t[b + "_error_mjy"].to_numpy(float) / ZERO_POINT[b] for b in BANDS], 1)

        def colour(name):
            return np.interp(self.bp_rp, colours.bp_rp, colours[name])

        self.photosphere = np.exp(-(self.g[:, None] - np.stack([colour("g_" + b) for b in BANDS], 1)) / MAGNITUDE)
        self.light = 10 ** ((colour("log_bolometric") - self.g) / 2.5)  # W m-2, from G and colour, no extinction
        s12, s3 = colour("scatter_w1w2"), colour("scatter_w3")
        self.scatter = np.stack([s12, s12, np.maximum(s3, 0.05), np.maximum(s3, 0.07)], 1)


def error_growth(g, dimming):
    """Factor by which the parallax error grows when a star of magnitude g gets fainter. The medians come from the
    stars within 300 pc, whose parallaxes are so large that the 10-sigma cut does not favour small errors."""
    near = pd.read_parquet(data("limits/near_sample.parquet"), columns=["g", "parallax_error"])
    edges = np.arange(7.75, 21.3, 0.5)
    centres, group = 0.5 * (edges[1:] + edges[:-1]), near.groupby(np.digitize(near.g, edges) - 1).parallax_error
    known = [i for i, n in group.size().items() if n > 20 and 0 <= i < len(centres)]
    x, y = centres[known], np.log10(np.maximum.accumulate(group.median()[known].to_numpy()))
    beyond = 0.4 * np.maximum(g + dimming - x[-1], 0)  # fainter than the sample: photon noise or worse
    return 10 ** (np.interp(g + dimming, x, y) + beyond - np.interp(g, x, y))


class Swarms:
    """WISE fluxes of a swarm per W m-2 of its bolometric flux, in units of the zero points."""

    def __init__(self):
        self.bands = Bands()
        self.grid = np.array([self.shape(t) for t in FIT_TEMPERATURES])

    def shape(self, temperature):
        h, c, sigma = 6.62607015e-34, 2.99792458e8, 5.670374e-8
        per_flux = np.pi * 2 * h * c * 1e18 / (sigma * temperature**4) * 1e29  # B_nu to mJy for 1 W m-2
        return np.array([self.bands.flux(per_flux * blackbody(GRID, temperature), b) / self.bands.zero_point[b] for b in BANDS])

    def fit(self, photosphere, scatter, light, flux, error, near=None, chunk=20000):
        """Star (free within 25 per cent) plus one blackbody. Returns ratio and chi-squared of the best temperature;
        with near=(T, ratio): the smallest chi-squared within a factor 1.2 of T with at least that ratio."""
        use = np.ones(len(FIT_TEMPERATURES), bool) if near is None else abs(np.log(FIT_TEMPERATURES / near[0])) <= np.log(1.2) + 1e-9
        shapes, out = self.grid[use], []
        for i in range(0, len(flux), chunk):
            p, f, lum = photosphere[i : i + chunk], flux[i : i + chunk], light[i : i + chunk, None]
            w = 1 / (error[i : i + chunk] ** 2 + (scatter[i : i + chunk] / MAGNITUDE * p) ** 2 + (CALIBRATION * abs(f)) ** 2)
            prior = 1 / 0.25**2
            a11, b1, c = ((w * p * p).sum(1) + prior)[:, None], ((w * p * f).sum(1) + prior)[:, None], ((w * f * f).sum(1) + prior)[:, None]
            a12, a22, b2 = (w * p) @ shapes.T, w @ (shapes**2).T, (w * f) @ shapes.T
            swarm = np.maximum((a11 * b2 - a12 * b1) / (a11 * a22 - a12**2), 0)
            star = (b1 - a12 * swarm) / a11
            chi2 = c - 2 * (b1 * star + b2 * swarm) + a11 * star**2 + 2 * a12 * star * swarm + a22 * swarm**2
            ratio = swarm / np.maximum(star, 1e-3) / lum
            if near is not None:  # move solutions below the wanted ratio to its edge
                y = near[1] * lum
                edge = c - (b1 + b2 * y) ** 2 / (a11 + 2 * a12 * y + a22 * y**2)
                chi2 = np.where(ratio >= near[1], chi2, edge)
            best = chi2.argmin(1)
            row = np.arange(len(best))
            out.append(np.c_[ratio[row, best], chi2[row, best]])
        return np.concatenate(out).T


class ImageTest:
    """Share of sources on the star that the image measurement recovers, from artificial sources in real W3 images."""

    def __init__(self):
        a = pd.read_parquet(data("limits/artificial_sources.parquet"))
        self.offset, self.compact = np.hypot(a.dx_arcsec, a.dy_arcsec).to_numpy(), (a.fwhm_arcsec < 16).to_numpy()
        self.sigma = np.hypot(np.interp(np.log(a.w3_snr.clip(5, 40)), np.log([6, 8.5, 12.5, 20, 30]), [1.01, 0.66, 0.49, 0.31, 0.26]), 0.12)
        edges = np.geomspace(5, 40, 9)
        self.x, self.bin = np.log(np.sqrt(edges[1:] * edges[:-1])), np.digitize(a.w3_snr, edges[1:-1])

    def curve(self, passed):
        """Recovery as a function of the S/N, constant above 40."""
        y = np.bincount(self.bin, passed, len(self.x)) / np.bincount(self.bin, minlength=len(self.x))
        return lambda snr: np.interp(np.log(np.clip(snr, 5, 40)), self.x, y)

    def within(self, radius, compact=True):
        return self.curve((self.offset < radius) & (self.compact | (not compact)))

    def on_star(self):
        return self.curve(self.compact & (self.offset < 2.45 * self.sigma))


# ---------------------------------------------------------------- 300 to 1500 pc
FAR_SHARES, FAR_TEMPERATURES = (0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9), (150, 200, 250, 300, 400, 500)
WINDOW = 2.4  # arcsec; beyond it AllWISE starts to list star and neighbour separately
SPLIT = 185.0  # K; colder excesses are compared with the recovery at 150 K
OTHER_LOSSES = 0.98  # stars with a fitted photosphere (0.986) and a clean W3 artefact flag (0.9975)
# The survey took the photosphere from its extinction fit, not from G and colour as here. Repeating its own recipe lowers the
# number searched by at most 3.2 per cent (share 0.1, 200-300 K) and raises no limit by more than 2.3 per cent.


def far_sensitivity():
    """Stars (counted before the W3 cut) in which a swarm would have been found, for each share and temperature."""
    stars, swarms, image = Stars(pd.read_parquet(data("limits/far_sample.parquet"))), Swarms(), ImageTest()
    absolute = stars.g + 5 * np.log10(stars.parallax) - 10
    in_window, on_star, rows = image.within(WINDOW), image.on_star(), []
    for share in FAR_SHARES:
        ratio, dimming = share / (1 - share), -2.5 * np.log10(1 - share)
        kept = stars.parallax > 10 * stars.parallax_error * error_growth(stars.g, dimming)
        kept &= (absolute + dimming < 9) & (absolute + dimming < 4.4 * stars.bp_rp + 4.5)
        seen_light = stars.light * (1 - share)
        for t in FAR_TEMPERATURES:
            flux = stars.flux * (1 - share) + (ratio * seen_light)[:, None] * swarms.shape(t)
            bare = stars.photosphere / stars.photosphere[:, :1] * flux[:, :1]  # the survey scales the star to W1
            error = np.hypot(np.hypot(stars.error, stars.scatter / MAGNITUDE * bare), CALIBRATION * abs(flux))
            snr = flux[:, 2] / stars.error[:, 2]
            fitted, chi2 = swarms.fit(bare, stars.scatter, seen_light, flux, stars.error)
            excess = kept & ((flux - bare)[:, 2] > 5 * error[:, 2]) & (snr > 5)
            found = excess & (fitted >= 0.8 * ratio) & (fitted > 0.05)
            single, w = found & (chi2 <= MAX_CHI2), SAMPLING * OTHER_LOSSES
            rows.append(dict(
                intercepted_share=share, T=t, stars=SAMPLING * len(stars.g), still_in_sample=SAMPLING * kept.sum(),
                w3_excess=SAMPLING * excess.sum(), fitted_ratio=SAMPLING * found.sum(), one_temperature=SAMPLING * single.sum(),
                searched=w * in_window(snr)[single].sum(), searched_on_star=w * on_star(snr)[single].sum(),
                searched_any_spectrum=w * in_window(snr)[found].sum(), detected_without_swarm=stars.table.detected_w3[single].mean()))
    return pd.DataFrame(rows)


def on_star_density(excesses, deficit=True):
    """Posterior density of the number of sources that lie on their star, among excesses with measured offsets.

    Chance galaxies have a constant density per unit area. With deficit=True it may fall towards the star (a bright
    galaxy spoils the Gaia measurement): depth 0-0.7 and width 0.5-1.7 arcsec, all equally probable beforehand."""
    number, grid = np.arange(0, 200, 0.5), np.linspace(0, WINDOW, 481)
    depths, widths = (np.linspace(0, 0.7, 8), (0.5, 0.8, 1.2, 1.7)) if deficit else ((0.0,), (1.0,))
    q = excesses[excesses.offset_arcsec < WINDOW]
    classes = [q[q.sigma_arcsec.between(a, b, inclusive="left")] for a, b in ((0, 0.45), (0.45, 0.8), (0.8, 1.6))]
    phi, total = np.linspace(0, 1, 401), np.zeros(len(number))
    logs = []
    for depth in depths:
        for width in widths:
            profile = 2 * np.pi * grid * (1 - depth * np.exp(-(grid**2) / 2 / width**2))
            norm, log_l = np.trapezoid(profile, grid), 0.0
            for c in classes:
                if not len(c):
                    continue
                r, s, part = c.offset_arcsec.to_numpy(float), c.sigma_arcsec.to_numpy(float), len(c) / len(q)
                inside = 1 - 0.93 * np.exp(-(WINDOW**2) / 2 / s**2) - 0.07 * np.exp(-(WINDOW**2) / 8 / s**2)
                centred = (0.93 * rayleigh(r, s) + 0.07 * rayleigh(r, 2 * s)) / inside
                chance = 2 * np.pi * r * (1 - depth * np.exp(-(r**2) / 2 / width**2)) / norm
                shape = np.log(np.maximum(phi[:, None] * centred + (1 - phi[:, None]) * chance, 1e-300)).sum(1)
                galaxies = np.linspace(max(0.6 * len(c) - 10, 0.01), 1.25 * len(c) + 15, 120)
                real = number[:, None] * part
                every = real + galaxies
                log = np.interp(real / every, phi, shape) + len(c) * np.log(every) - every
                peak = log.max(1, keepdims=True)
                log_l = log_l + peak[:, 0] + np.log(np.exp(log - peak).sum(1))
            logs.append(log_l)
    if np.isscalar(logs[0]):  # nothing within the window
        return number, np.exp(-number)
    logs = np.array(logs)
    return number, np.exp(logs - logs.max()).sum(0)


def far_excesses():
    e = pd.read_parquet(data("limits/far_excesses.parquet"))
    return e[e.position_problem == ""]


def far_limits(sensitivity, draws=200000, seed=8):
    """Limits per million stars for swarms that intercept at least the stated share."""
    e, rng, rows = far_excesses(), np.random.default_rng(seed), []
    for share in (0.1, 0.2, 0.3, 0.5):
        q = e[e.ratio >= 0.8 * share / (1 - share)]
        single = q[q.chi2 <= MAX_CHI2]
        near = int((single.offset_arcsec < 2.45 * single.sigma_arcsec).sum())
        for label, highest in (("exactly the share", share), ("up to 70 per cent", 0.7), ("up to 90 per cent", 0.9)):
            s = sensitivity[sensitivity.intercepted_share.between(share - 1e-9, highest + 1e-9)]
            cold, warm = s[s["T"] < SPLIT].searched.min(), s[s["T"] > SPLIT].searched.min()
            row = dict(intercepted_share=share, holds_for=label, searched_150K=cold, searched_200_500K=warm,
                       excesses_within_window=int((single.offset_arcsec < WINDOW).sum()), excesses_on_star=near)
            for name, deficit in (("limit_per_million", True), ("limit_flat_background", False)):
                rate = np.zeros(draws)
                for part, stars in ((single[single["T"] < SPLIT], cold), (single[single["T"] >= SPLIT], warm)):
                    number, density = on_star_density(part, deficit)
                    c = np.cumsum(density)
                    rate += np.interp(rng.random(draws), np.r_[0, c / c[-1]], np.r_[number, number[-1]]) / stars
                rate *= np.exp(0.05 * rng.normal(size=draws))
                row[name] = 1e6 * np.quantile(rate, CONFIDENCE)
            row["limit_nothing_subtracted"] = 1e6 * poisson_upper(near) / s.searched_on_star.min()
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- within 300 pc
NEAR_TEMPERATURES, NEAR_RATIOS = (150, 200, 250, 300, 400, 500, 600), (0.1, 0.3, 1.0, 3.0, 9.0)
NEAR_WINDOW = 4.0  # arcsec


def near_sensitivity(light_lost=True, recall_stars=4000, seed=5):
    """Stars within 300 pc in which a swarm would give a 7-sigma W3 excess, and the share that passes the fit.

    light_lost=False is a check on energy: there the swarm radiates ratio x the light of the star WITHOUT a swarm: too bright by a factor 1+ratio."""
    stars, swarms, rng = Stars(pd.read_parquet(data("limits/near_sample.parquet"))), Swarms(), np.random.default_rng(seed)
    image, rows = ImageTest(), []
    measured, compact = image.within(NEAR_WINDOW, compact=False), image.within(4.6)
    good = np.isfinite(stars.flux + stars.error).all(1)
    for ratio in NEAR_RATIOS:
        dimming = 2.5 * np.log10(1 + ratio)
        kept = (stars.parallax > 10 * stars.parallax_error * error_growth(stars.g, dimming)) & (stars.g + dimming < 20.7)
        left = 1 / (1 + ratio) if light_lost else 1.0
        light, bare = stars.light * left, stars.photosphere * left
        for t in NEAR_TEMPERATURES:
            swarm = (ratio * light)[:, None] * swarms.shape(t)
            total = swarm[:, 2] + bare[:, 2]
            noise = np.sqrt(stars.error[:, 2] ** 2 + (stars.scatter[:, 2] ** 2 + 0.10**2) / MAGNITUDE**2 * bare[:, 2] ** 2 + (0.05 * total) ** 2)
            probed = swarm[:, 2] >= 7 * noise
            snr = total / stars.error[:, 2]
            i = np.flatnonzero(probed & good)
            i = rng.choice(i, min(len(i), recall_stars), replace=False)
            flux = stars.flux[i] * left + swarm[i] * (1 + CALIBRATION * rng.normal(size=(len(i), 4)))
            chi2 = swarms.fit(bare[i], stars.scatter[i], light[i], flux, stars.error[i], near=(t, ratio))[1]
            error = np.sqrt(stars.error[i, 2] ** 2 + (stars.scatter[i, 2] / MAGNITUDE * bare[i, 2]) ** 2 + (0.05 * flux[:, 2]) ** 2)
            accepted = (chi2 <= MAX_CHI2) & (flux[:, 2] - bare[i, 2] >= 5 * error)
            for distance in (100, 300):
                k = probed & kept & (stars.parallax >= 1000 / distance)
                rows.append(dict(T=t, ratio=ratio, within_pc=distance, stars=SAMPLING * int((stars.parallax >= 1000 / distance).sum()), probed=SAMPLING * int(k.sum()),
                                 accepted_by_fit=accepted.mean(), position_measured=measured(snr[k]).mean(), position_compact=compact(snr[k]).mean()))
    return pd.DataFrame(rows)


def near_upper(excesses, separations, weights, expected, draws=400000, seed=23):
    """95 per cent limit and best value of the number of sources on their star.

    separations and weights: chance galaxies from the forward model, blurred here with the position errors of the
    excesses. Their number has a log-normal prior of width 0.5 around the expected one; 9 per cent of the real
    sources may lie anywhere in the window. As between 300 and 1500 pc, galaxies may be rarer close to the star
    (a bright galaxy spoils the Gaia measurement): depth 0-0.7 and width 0.5-1.7 arcsec, all equally probable beforehand.
    The number of galaxies returned is the one without this deficit."""
    rng = np.random.default_rng(seed)
    theta = rng.choice(separations, draws, p=weights / weights.sum())
    blur = rng.choice(excesses.sigma_arcsec.to_numpy(float), draws)
    edges = np.arange(0, NEAR_WINDOW + 0.01, 0.5)
    seen = np.hypot(theta + blur * rng.normal(size=draws), blur * rng.normal(size=draws))
    middle = 0.5 * (edges[1:] + edges[:-1])
    q = excesses[excesses.offset_arcsec < NEAR_WINDOW]
    r, s = q.offset_arcsec.to_numpy(float), q.sigma_arcsec.to_numpy(float)
    centred = 0.91 * rayleigh(r, s) + 0.09 * 2 * r / NEAR_WINDOW**2
    plain = max(expected * (seen < NEAR_WINDOW).mean(), 0.02)
    number, galaxies = np.arange(0, 160, 0.2), np.geomspace(0.02, max(6 * plain, 3 * len(q) + 5), 500)
    logs = []
    for depth in np.linspace(0, 0.7, 8):
        for width in (0.5, 0.8, 1.2, 1.7):
            left = 1 - depth * np.exp(-(theta**2) / 2 / width**2)
            counts = np.histogram(seen, edges, weights=left)[0]
            mu = max(expected * counts.sum() / draws, 0.02)
            chance = 2 * r * np.interp(r, middle, counts / np.diff(edges**2)) / counts.sum()
            log = np.zeros((len(number), len(galaxies)))
            for a, b in zip(centred, chance):
                log += np.log(number[:, None] * a + galaxies * b + 1e-300)
            log -= number[:, None] + galaxies + 0.5 * (np.log(galaxies / mu) / 0.5) ** 2  # flat in log(galaxies) on this grid
            peak = log.max()
            logs.append(peak + np.log(np.exp(log - peak).sum(1) + 1e-300))
    logs = np.array(logs)
    p = np.exp(logs - logs.max()).sum(0)
    return len(q), plain, number[p.argmax()], quantile(number, p)


def near_limits(sensitivity):
    """The table of limits within 300 pc and |b|>=20 deg."""
    e, galaxies, rows = pd.read_parquet(data("limits/near_excesses.parquet")), pd.read_parquet(data("limits/near_chance_galaxies.parquet")), []
    for row in sensitivity.itertuples():
        t, ratio, distance = row.T, row.ratio, row.within_pc
        model = galaxies[(galaxies["T"] == t) & np.isclose(galaxies.ratio, ratio)]
        expected = model.expected_number[model.distance_pc <= distance].sum()
        if len(model) < 30:  # too few simulated galaxies: borrow the shape found for ratio 0.1
            model = galaxies[(galaxies["T"] == t) & np.isclose(galaxies.ratio, 0.1)]
        q = e[e[f"fits_{t}K_{ratio:g}"] & (e.parallax >= 1000 / distance) & e.sigma_arcsec.notna()]
        out = dict(row._asdict(), compatible=len(q))
        out.pop("Index")
        for name, x in (("", q), ("_without_listed_young", q[~q.listed_young_or_disc])):
            pool = x if len(x) else e[e.sigma_arcsec.notna()].assign(offset_arcsec=99.0)
            n, mu, best, upper = near_upper(pool, model.separation_arcsec.to_numpy(), model.expected_number.to_numpy(), expected)
            out.update({"within_4_arcsec" + name: n, "expected_galaxies": mu, "best_on_star" + name: best, "upper_on_star" + name: upper})
            searched = row.probed * row.accepted_by_fit * row.position_measured
            out["limit_per_million" + name] = 1e6 * upper / searched
        rows.append(out)
    return pd.DataFrame(rows)


def any_spectrum_limits(sensitivity):
    """Within 300 pc, every 7-sigma W3 excess counts, whether or not one temperature describes it."""
    e, rows = pd.read_parquet(data("limits/near_excesses_any_spectrum.parquet")), []
    fall_off = [0, 0.8, 1.0, 1.4, 1.8, 2.25, 2.75, 3.25, 3.75, 4.25], np.array([706, 706, 706, 686, 638, 564, 464, 377, 274, 176]) / 706
    grid = np.linspace(0, NEAR_WINDOW, 2001)
    for ratio in (0.1, 0.3, 1.0, 3.0):
        s = sensitivity[(sensitivity.within_pc == 300) & np.isclose(sensitivity.ratio, ratio)]
        worst = s.loc[s.probed.idxmin()]
        q = e[e.ratio >= ratio]
        measured = q.measured.mean()
        q = q[q.measured & (q.fwhm_arcsec < 16) & (q.offset_arcsec < NEAR_WINDOW)]
        r, sigma = q.offset_arcsec.to_numpy(float), q.sigma_arcsec.to_numpy(float)
        number, other = np.linspace(0, max(len(q), 30), 600), np.linspace(0, max(1.6 * len(q), 12), 300)
        logs = []
        for depth in np.linspace(0, 0.7, 8):  # galaxies may be rarer close to the star, as in near_upper
            for width in (0.5, 0.8, 1.2, 1.7):
                shape = lambda x: 2 * np.pi * x * np.interp(x, *fall_off) * (1 - depth * np.exp(-(x**2) / 2 / width**2))
                chance, log = shape(r) / np.trapezoid(shape(grid), grid), -number[:, None] - other
                for a, b in zip(rayleigh(r, sigma), chance):
                    log = log + np.log(np.maximum(number[:, None] * a + other * b, 1e-300))
                logs.append(log.max() + np.log(np.exp(log - log.max()).sum(1) + 1e-300))
        p = np.exp(np.array(logs) - np.max(logs)).sum(0)
        upper = quantile(number, p)
        rows.append(dict(ratio=ratio, worst_T=worst["T"], probed=worst.probed, share_measured=measured, within_4_arcsec=len(q), best_on_star=number[p.argmax()], upper_on_star=upper,
                         limit_per_million=1e6 * upper / (worst.probed * measured * worst.position_compact)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- old stars
def old_dwarf_limits():
    """No old main-sequence star with a swarm was found. The number searched contains the losses through dimming, W3 S/N > 10,
    position, artefact flag, extension flag and image test, but not the 1.4 per cent of stars without a fitted photosphere."""
    d = pd.read_csv(data("limits/old_dwarfs_searched.csv"))
    d["limit_per_million_if_none"] = 1e6 * poisson_upper(0) / d.stars_searched
    d["limit_per_million_if_one"] = 1e6 * poisson_upper(1) / d.stars_searched
    return d


def known_age_limits():
    """Stars with a published age; every source that may belong to its star counts as a swarm.

    The swarm dims its star by 1/(1+ratio) and radiates that share of the light. A source that is open or doubtful for a
    ratio of at least 0.1 is one for 0.01 too; each is counted once. Where S/N is at most 2, the catalogue gives the
    limit measured flux + 2 sigma, so sigma = limit / (2 + S/N), without negative S/N."""
    s, swarms, on_star, rows = pd.read_parquet(data("limits/known_age_stars.parquet")), Swarms(), ImageTest().on_star(), []
    open_sources = pd.read_csv(data("limits/known_age_open_sources.csv"))
    light = s.flux_1e13_w_m2.to_numpy(float) * 1e-13
    flux3, flux4 = 10 ** (-0.4 * s.w3.to_numpy(float)), 10 ** (-0.4 * s.w4.to_numpy(float))
    error3, error4 = (np.where(n > 2, f / np.maximum(n, 2), f / (2 + np.maximum(np.nan_to_num(n), 0))) for f, n in ((flux3, s.w3_snr.to_numpy(float)), (flux4, s.w4_snr.to_numpy(float))))
    bare3 = 10 ** (-0.4 * (s.k.to_numpy(float) - 0.068))
    for ratio in (0.1, 0.01):
        seen = 1 / (1 + ratio)
        star3, star4 = seen * bare3, 1.03 * seen * bare3
        is_open = open_sources[f"open_at_{ratio:g}"]
        unresolved, doubtful = int(is_open.sum()), int((is_open | open_sources["open_at_0.1"] | open_sources["doubtful_at_0.1"]).sum())
        for t in (150, 200, 300, 450, 500):
            add3, add4 = (seen * ratio * light * swarms.shape(t)[i] for i in (2, 3))
            by_w3 = (add3 > 5 * np.hypot(error3, 0.04 * (star3 + add3))) & (add3 > 0.35 * star3) & s.w3_flag_clean.to_numpy()
            by_w4 = ~by_w3 & (add4 > 5 * np.hypot(error4, 0.04 * (star4 + add4))) & s.w4_flag_clean.to_numpy()
            searched = on_star(((star3 + add3) / error3)[by_w3]).sum() + 0.8 * by_w4.sum()
            rows.append(dict(ratio=ratio, T=t, stars=len(s), would_enter_list=int(by_w3.sum() + by_w4.sum()), searched=searched,
                             open_sources=unresolved, one_star_in=searched / poisson_upper(unresolved),
                             open_with_doubtful=doubtful, one_star_in_with_doubtful=searched / poisson_upper(doubtful)))
    return pd.DataFrame(rows)


def other_limits():
    d = pd.read_csv(data("limits/other_searches.csv"))
    d["limit_per_million"] = 1e6 * poisson_upper(d.open_sources) / d.stars_searched
    return d


def main(argv=None):
    samples = ["far", "near", "old", "known", "other"]
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("names", nargs="*", metavar="sample", help="any of: " + " ".join(samples))
    names = a.parse_args(argv).names or samples
    if unknown := set(names) - set(samples):
        a.error("unknown sample: " + " ".join(unknown))
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)
    if "far" in names:
        s = far_sensitivity()
        s.to_csv(results("limits/far_sensitivity.csv"), index=False)
        t = far_limits(s)
        t.to_csv(results("limits/far_limits.csv"), index=False)
        print(s.to_string(), t.to_string(), sep="\n\n")
    if "near" in names:
        s = near_sensitivity()
        t, a = near_limits(s), any_spectrum_limits(s)
        t.to_csv(results("limits/near_limits.csv"), index=False)
        a.to_csv(results("limits/near_limits_any_spectrum.csv"), index=False)
        for d in (300, 100):
            print(f"\nwithin {d} pc, stars per million\n", t[t.within_pc == d].pivot(index="T", columns="ratio", values="limit_per_million").round(2).to_string())
        print("\nany spectrum\n", a.to_string())
    if "old" in names:
        t = old_dwarf_limits()
        t.to_csv(results("limits/old_dwarf_limits.csv"), index=False)
        print("\n", t[(t.definition == "strict") & (t.w3_limit == 9.5)].to_string())
    if "known" in names:
        t = known_age_limits()
        t.to_csv(results("limits/known_age_limits.csv"), index=False)
        print("\n", t.to_string())
    if "other" in names:
        t = other_limits()
        t.to_csv(results("limits/other_limits.csv"), index=False)
        print("\n", t.to_string())


if __name__ == "__main__":
    main()
