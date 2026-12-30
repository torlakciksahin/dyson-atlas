"""Could a galaxy behind the star produce the infrared spectrum?

The star plus one of 138 galaxy spectra, at redshifts from 0 to 3, is fitted to the same SPHEREx and WISE data as in dysonatlas.fitting and
compared with the star plus the swarm model of its class (dysonatlas.classes). A galaxy may give at most 5 per cent of the red light of the star,
because the optical images would show a brighter one.

The rule. Thousands of galaxy spectra are tried against one swarm model, so one of them often fits a real swarm better by chance. The
gain (chi-squared of the swarm model minus that of the best galaxy) is therefore compared with simulated swarms: the class model of the star
on the spectra of the comparison stars, with the errors of the star. Their temperatures lie between the 30 steps of the fit, evenly within
half a step on either side of the best temperature, because those of real stars do. A template set speaks for a galaxy if the gain exceeds 9
and fewer than 1 per cent of 1000 simulated swarms reach it. A galaxy is the better explanation if three of the five sets speak for it. A set
whose share lies within three standard errors of the limit is repeated with 100,000 other simulations, and that share counts (`galaxy_p`;
`galaxy_p_first` keeps the first one).

The power. The same rule is applied to real galaxies that replace the swarm at the same 12 micron brightness. A star that passes with low power
is one whose spectrum does not exclude a galaxy.

This module is used by dysonatlas.classes and dysonatlas.pipelines and has no command of its own.
"""
import numpy as np
import pandas as pd

from .config import seed
from .fitting import CENTRES, MAX_P, MIN_FAILED, MIN_GAIN, SETS

RP_ZERO_POINT = 2.555e6  # mJy
MAX_RED_LIGHT = 0.05
SIMULATIONS = 1000  # simulated swarms for each template set
REPEAT = 100_000  # the same for a share too close to the limit
REAL, PER_TYPE = 2000, 12  # real galaxies for the power (error 0.01 or less): drawn from all, and for each of the 138 types
SIMILAR = 0.4  # mag; the galaxies for the power have the W3-W4 colour of the swarm within this
W3 = len(CENTRES) + 2  # place of W3 among the data


class BestOf:
    """Star plus one spectrum of a list, for many spectra at once. The star and its slope are projected out first."""

    def __init__(self, s, shapes):
        self.fit, star = s["fit"], np.r_[s["star"], s["broad"]]
        use, error = self.fit.use, self.fit.error
        self.base = np.c_[star, s["scale"] * np.r_[np.log(CENTRES / 2.0), 0.6 * np.ones(5)] * star]
        self.q, _ = np.linalg.qr(np.r_[self.base[use] / error[use][:, None], [[0, 1 / 0.03]]])
        a = np.c_[shapes[:, use] / error[use], np.zeros(len(shapes))]
        a = np.where(np.isfinite(a).all(1)[:, None], a, 0)  # a spectrum with gaps is never the best
        a = a - (a @ self.q) @ self.q.T
        self.length = np.sqrt((a**2).sum(1))
        self.unit = a / np.where(self.length > 0, self.length, 1)[:, None]

    def rest(self, spectra):
        spectra = np.atleast_2d(spectra)
        y = np.c_[spectra[:, self.fit.use] / self.fit.error[self.fit.use], np.zeros(len(spectra))]
        return y - (y @ self.q) @ self.q.T

    def __call__(self, spectra, chunk=400):
        """chi-squared of the best shape, its place in the list, and its strength."""
        y = self.rest(spectra)
        k, most = np.empty(len(y), int), np.empty(len(y))
        for i in range(0, len(y), chunk):
            a = np.maximum(y[i:i + chunk] @ self.unit.T, 0)
            k[i:i + chunk] = a.argmax(1)
            most[i:i + chunk] = a.max(1)
        return (y**2).sum(1) - most**2, k, most / np.where(self.length[k] > 0, self.length[k], 1)

    def each(self, spectrum):
        """chi-squared of every shape for one spectrum; infinite where the shape would have to be subtracted."""
        y = self.rest(spectrum)[0]
        a = self.unit @ y
        return np.where(a > 0, (y**2).sum() - a**2, np.inf)


def faint_enough(table, excess, rp):
    """Galaxies as bright as the excess at 12 micron (mJy) that would add less than 5 per cent to the red light."""
    return (table.red_light * excess < MAX_RED_LIGHT * RP_ZERO_POINT * 10 ** (-0.4 * rp)).values


def compare(star, spectra, names, redshifts, model=None):
    """The best galaxies for each template set.
    `model` gives chi-squared of the swarm model for each set; without it the galaxies are compared with one blackbody."""
    rows = []
    for n, s in star.sets.items():
        y = np.nan_to_num(s["y"])
        blackbody = s["fit"](y)["chi1"][0]
        chi2 = BestOf(s, spectra).each(y)
        k = chi2.argmin()
        reached = blackbody if model is None else model[n]
        by_type = pd.Series(chi2 - reached, index=names).groupby(level=0).min().sort_values()
        rows.append(dict(n_reference=n, chi2_blackbody=blackbody, chi2_model=reached, best_galaxy=names[k], redshift=redshifts[k], best_difference=by_type.iloc[0],
                         second_difference=by_type.iloc[1], types=len(by_type), types_within_4=int((by_type < 4).sum())))
    return rows


# ---- the rule, and how often it is right ----
def colour(spectra):
    """W3-W4 up to a constant."""
    return -2.5 * np.log10(np.maximum(spectra[..., W3 + 1], 1e-9) / np.maximum(spectra[..., W3], 1e-9))


def real_galaxies(swarm, spectra, names, rng):
    """Places in the list: REAL galaxies with the colour of the swarm, then the PER_TYPE redshifts of each type that come closest to it."""
    good = np.flatnonzero(np.isfinite(spectra).all(1))
    d = abs(colour(spectra) - colour(swarm))
    similar = good[d[good] < SIMILAR]
    similar = similar if len(similar) > 20 else good[np.argsort(d[good], kind="stable")[:50]]
    types = sorted(set(names[good]))
    each = [rng.choice((k := good[names[good] == t])[np.argsort(d[k], kind="stable")[:PER_TYPE]], PER_TYPE) for t in types]
    return rng.choice(similar, REAL), np.concatenate(each), types


def too_close(share, count):
    """Is the simulated share within three of its errors of the limit?"""
    return abs(share - MAX_P) < 3 * np.sqrt(MAX_P * (1 - MAX_P) / count)


def judge(name, star, models, spectra, names, redshifts, count=SIMULATIONS, power=True, repeat=REPEAT):
    """The rule for one star.

    models[n] = (brightness of the star, spectrum of the swarm, function that gives chi-squared of the class model for many spectra,
    spectra of the same swarm at temperatures between the steps of the fit).
    Returns one row for each template set, one row for each type of galaxy, and the rates of the complete rule:
    the shares of simulated swarms and of real galaxies for which three sets speak for a galaxy.
    The random numbers depend only on the name of the star and on the set, not on the other stars or on `power`."""
    own_seed = seed(name)
    rows, kinds, limits, tests = [], [], {}, {}
    for n in SETS:
        s, (brightness, swarm, swarm_chi2, between) = star.sets[n], models[n]
        best = BestOf(s, spectra)

        def gain(y, swarm_chi2=swarm_chi2, best=best):
            return swarm_chi2(y) - best(y)[0]

        tests[n], bare = gain, np.r_[brightness, 0.0, 0.0]
        own = gain(np.nan_to_num(s["y"]))[0]
        swarms = lambda size, rng, n=n, bare=bare, between=between: star.simulate(n, bare, 0, size, rng, extra=between[rng.integers(len(between), size=size)])
        simulated = swarms(count, np.random.default_rng([own_seed, n]))
        chance = gain(simulated)
        limits[n] = max(MIN_GAIN, np.quantile(chance, 1 - MAX_P))
        p = first = (1 + (chance >= own - 1e-9).sum()) / (1 + count)
        if own > MIN_GAIN and too_close(p, count) and repeat > count:
            rng, reached = np.random.default_rng([own_seed, n, 2]), 0
            for size in np.diff(np.r_[np.arange(0, repeat, 10_000), repeat]):
                reached += (gain(swarms(size, rng)) >= own - 1e-9).sum()
            p = (1 + reached) / (1 + repeat)
        row = dict(n_reference=n, galaxy_gain=own, galaxy_p=p, galaxy_p_first=first, galaxy_limit=limits[n],
                   swarms_above_9=(chance > MIN_GAIN).mean(), galaxy_power=np.nan)
        if power and swarm[W3] > 0:
            rng = np.random.default_rng([own_seed, n, 1])
            similar, each, types = real_galaxies(swarm, spectra, names, rng)
            pick = np.r_[similar, each]
            galaxies = star.simulate(n, bare, 0, len(pick), rng, extra=spectra[pick] * (swarm[W3] / spectra[pick, W3])[:, None])
            found = gain(galaxies) > limits[n]
            row["galaxy_power"] = found[:REAL].mean()
            kinds.append(pd.DataFrame(dict(type=names[each], redshift=redshifts[each], colour_difference=abs(colour(spectra[each]) - colour(swarm)), power=found[REAL:])))
        rows.append(row)
    # the complete rule: every simulated star passes through all five sets, as a real star does
    three = lambda y: float((sum((tests[n](y) > limits[n]).astype(int) for n in SETS) >= MIN_FAILED).mean())
    rates = dict(galaxy_false=three(simulated), galaxy_rule_power=three(galaxies[:REAL]) if kinds else np.nan)
    by_type = pd.concat(kinds).groupby("type").agg(redshift=("redshift", "median"), colour_difference=("colour_difference", "median"), power=("power", "mean")).reset_index() if kinds else None
    return rows, by_type, rates
