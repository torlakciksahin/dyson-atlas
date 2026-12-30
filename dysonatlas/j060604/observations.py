"""The measurements of J060604 and the comparison of a model with them. Every model goes through this module.

A model gives a `Cycle`: its light at equal steps of phase. The comparison adds a steady cool blackbody (if the model has one), a free
phase, and seven numbers that are the same for all models: the level of the star in W1 and W2, the gains of three SPHEREx detectors, and
the strength and phase of the 50.1-d modulation seen by SPHEREx, which no model explains.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..config import data

PERIOD, ORIGIN = 670.8, 58450.0  # d; the date of phase zero
FAST_PERIOD, FAST_ORIGIN = 50.1, 61100.0
AU, SOLAR_LUMINOSITY, STEFAN_BOLTZMANN = 1.495979e11, 3.828e26, 5.670374e-8  # SI units
DISTANCE = 2200 * 206264.8  # au
LUMINOSITY = 2.1  # solar luminosities
FAR_FLUX = LUMINOSITY * SOLAR_LUMINOSITY / (4 * np.pi * (DISTANCE * AU) ** 2)  # starlight at the Earth, W/m2

CENTRES = (3.3526, 4.6028, 11.5608, 22.0883)  # W1 to W4, micron
SPHEREX = np.linspace(2.95, 5.05, 43)  # wavelengths between which the spectrum of a model is interpolated, micron
NEAR_INFRARED = np.linspace(1.62, 2.4, 14)
TEMPERATURES = np.geomspace(40, 3500, 700)
OPTICAL_SCATTER = 0.0033  # of single Gaia transits, added to their errors


def star(wavelength):
    """Flux of the star (mJy) from field stars of the same colour, 1.6 to 30 micron."""
    return 0.3155 * (4.603 / wavelength) ** 1.936


def planck(wavelength, temperature):
    """Flux at the Earth of a black surface with a projected area of 1 au2, in mJy."""
    x = 14387.77 / (wavelength * temperature)
    return 2 * 6.62607e-34 * 2.99792e8 / (wavelength * 1e-6) ** 3 / np.expm1(x) * 1e29 / DISTANCE**2


@lru_cache
def response(band):
    """Wavelengths and weights that turn a spectrum into the flux in W1 to W4 (`band` 0 to 3). The flux is that of a star-like spectrum,
    F_nu ~ wavelength^-2, with the same signal."""
    wavelength, relative = np.loadtxt(data(f"wise_response/RSR-W{band + 1}.txt"), usecols=(0, 1)).T
    weight = relative / wavelength * np.abs(np.gradient(wavelength))
    return wavelength, weight / ((CENTRES[band] / wavelength) ** 2 * weight).sum()


@lru_cache
def spectra():
    """Light of 1 au2 in W1 to W4 and at SPHEREX (mJy), and its mean ratio to the star at 1.6 to 2.4 micron, for all TEMPERATURES."""
    rows = [response(b)[1] @ planck(response(b)[0][:, None], TEMPERATURES) for b in range(4)]
    rows += [planck(w, TEMPERATURES) for w in SPHEREX]
    rows.append(np.mean([planck(w, TEMPERATURES) / star(w) for w in NEAR_INFRARED], axis=0))
    return np.array(rows)


STAR = star(np.r_[CENTRES, SPHEREX])  # the star in the same rows, without the last


def blackbody(temperature):
    """The rows of `spectra` at any temperatures; the rows are the first axis."""
    x = (np.log(temperature) - np.log(TEMPERATURES[0])) / np.log(TEMPERATURES[1] / TEMPERATURES[0])
    i = np.clip(np.asarray(x).astype(int), 0, len(TEMPERATURES) - 2)
    table = spectra()
    return table[:, i] * (1 - (x - i)) + table[:, i + 1] * (x - i)


class Cycle(NamedTuple):
    """Light of a model at equal steps of phase (last axis) over one or more periods of 670.8 d."""
    infrared: np.ndarray  # W1 to W4 and at SPHEREX, mJy
    short: np.ndarray  # reflected starlight and heat in BP, G, RP and at 1.6 to 2.4 micron, as a share of the star
    periods: int = 1


def grey(heat, reflected, periods=1):
    """Cycle of a material that reflects the same share at all wavelengths below 2.5 micron. `heat`: rows of `spectra`."""
    return Cycle(heat[:-1], np.stack([reflected] * 3 + [reflected + heat[-1]]), periods)


class Observations:
    """The 1199 infrared values of the fit and the checks at shorter wavelengths, from data/j060604.csv. These contain a random 228 of the
    764 SPHEREx values at 3.0 to 3.8 micron; with `all_detector_4` the others are added from data/j060604_detector4.csv.
    `scatter`: additional error of W1 and W2 as a share of the flux, for irregular changes."""

    def __init__(self, all_detector_4=False, scatter=0.0):
        table = pd.read_csv(data("j060604.csv"))
        if all_detector_4:
            table = pd.concat([table, pd.read_csv(data("j060604_detector4.csv"))])
        of = {source: d.reset_index(drop=True) for source, d in table.groupby("source")}
        self.wise = [of["W1"], of["W2"], of["W3"], of["W4"]]
        self.wise_error = [np.hypot(np.hypot(d.error, 0.02 * d.value), scatter * d.value) for d in self.wise[:2]] + [d.error for d in self.wise[2:]]
        s = self.spherex = of["SPHEREx"]
        self.spherex_error = np.hypot(s.error, 0.03 * s.value)
        self.detector = s.detector.astype(int).values - 4
        self.spherex_star = star(s.wavelength_um.values)
        self.between = np.clip((s.wavelength_um.values - 3.35) / 1.25, 0, 1)  # 0 at W1, 1 at W2
        self.gaia = of["Gaia G"]
        self.gaia_error = np.hypot(self.gaia.error, OPTICAL_SCATTER).values
        x = (self.gaia.mjd.values - 57800) / 1000
        self.gaia_trend = np.c_[np.ones(len(x)), x, x**2]
        self.amplitudes = [of[s].iloc[0] for s in ("Gaia BP", "Gaia RP", "1.6-2.4 micron")]

    @property
    def number(self):
        """Number of infrared values, and of all values."""
        infrared = sum(len(d) for d in self.wise) + len(self.spherex)
        return infrared, infrared + len(self.gaia) + len(self.amplitudes)


def at(curves, time, phase, periods=1, row=None):
    """The curves (last axis: phase) at the given times. With `row`, one row for each time."""
    n = curves.shape[-1]
    x = ((2 * np.pi * (np.asarray(time) - ORIGIN) / PERIOD - phase) / (2 * np.pi * periods) % 1) * n
    i = x.astype(int) % n
    pick = (lambda j: curves[..., j]) if row is None else (lambda j: curves[row, j])
    return pick(i) * (1 - (x - np.floor(x))) + pick((i + 1) % n) * (x - np.floor(x))


def semi_amplitude(curve, periods=1):
    """Of the sinusoid with a period of 670.8 d, in the unit of the curve (last axis: phase)."""
    return 2 * abs(np.fft.rfft(curve)[..., periods]) / curve.shape[-1]


COMMON = dict(star_w1=(1, 0.7, 1.3), star_w2=(1, 0.7, 1.3), gain_4=(1, 0.7, 1.3), gain_5=(1, 0.7, 1.3), gain_6=(1, 0.7, 1.3), fast=(0.23, 0, 0.8), fast_phase=(0.5, -3.4, 3.4))


def deviations(o, cycle, p):
    """Deviations in units of the errors: a dictionary with the parts of the infrared fit and of the checks."""
    infrared, out = cycle.infrared, {}
    if "cool_area" in p:
        infrared = infrared + p["cool_area"] * blackbody(p["cool_temperature"])[:-1, None]
    when = dict(phase=p["phase"], periods=cycle.periods)
    for i, d in enumerate(o.wise):
        level = p[f"star_w{i + 1}"] * STAR[i] if i < 2 else 0  # the star is already subtracted from W3 and W4
        out[f"W{i + 1}"] = ((d.value - level - at(infrared[i], d.mjd, **when)) / o.wise_error[i]).values
    s = o.spherex
    x = (s.wavelength_um.values - SPHEREX[0]) / (SPHEREX[1] - SPHEREX[0])
    i = np.clip(x.astype(int), 0, len(SPHEREX) - 2)
    excess = at(infrared, s.mjd.values, row=4 + i, **when) * (1 - (x - i)) + at(infrared, s.mjd.values, row=5 + i, **when) * (x - i)
    excess = excess * (1 + p["fast"] * np.cos(2 * np.pi * (s.mjd.values - FAST_ORIGIN) / FAST_PERIOD - p["fast_phase"]))
    level = o.spherex_star * (p["star_w1"] + (p["star_w2"] - p["star_w1"]) * o.between)
    gain = np.array([p["gain_4"], p["gain_5"], p["gain_6"]])[o.detector]
    d = ((s.value - gain * (level + excess)) / o.spherex_error).values
    out["SPHEREx"] = np.sign(d) * np.where(abs(d) < 4, abs(d), 4 * np.sqrt(np.maximum(abs(d) / 2 - 1, 1)))  # chi-squared grows only linearly beyond 4 sigma
    out["calibration"] = np.r_[(p["star_w1"] - 1) / 0.012, (p["star_w2"] - 1) / 0.012, [(p[f"gain_{k}"] - 1) / 0.05 for k in (4, 5, 6)]]

    rest = (o.gaia.value.values - at(cycle.short[1], o.gaia.mjd.values, **when)) / o.gaia_error
    trend = o.gaia_trend / o.gaia_error[:, None]  # a slow change of the star in G, not seen in the infrared
    out["Gaia G"] = rest - trend @ np.linalg.lstsq(trend, rest, rcond=None)[0]
    predicted = semi_amplitude(cycle.short, cycle.periods)[[0, 2, 3]]
    out["semi-amplitudes"] = np.array([(a.value - m) / a.error for a, m in zip(o.amplitudes, predicted)])
    return out


INFRARED = ("W1", "W2", "W3", "W4", "SPHEREx", "calibration")


def chi_squared(parts, names=None):
    return float(sum((parts[k] ** 2).sum() for k in names or parts))


def fit(o, model, limits, start):
    """Least-squares fit of all values from one start. `model` turns the parameters into a Cycle; `limits` holds (lowest, highest) for each
    of them. Returns the parameters and the deviations."""
    limits = {**limits, **{k: v[1:] for k, v in COMMON.items()}}
    start = {**{k: v[0] for k, v in COMMON.items()}, **start}
    low, high = np.array([limits[k] for k in limits], float).T
    x = np.array([start[k] for k in limits], float)
    named = lambda x: dict(zip(limits, map(float, x)))
    residuals = lambda x: np.concatenate(list(deviations(o, model(named(x)), named(x)).values()))
    best = named(least_squares(residuals, x, bounds=(low, high), x_scale=0.2 * np.maximum(abs(x), 0.1), ftol=1e-10, xtol=1e-10, max_nfev=200).x)
    return best, deviations(o, model(best), best)
