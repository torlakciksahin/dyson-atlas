"""Models of J060604 in which debris is ground down to small grains of silicate and carbon.

The grains have a range of sizes, number ~ radius^-3.5 up to 1 mm. How they absorb, radiate and scatter follows from their size and
material (Mie theory), so there is no free reflectance.

bunched   Grains on eccentric orbits with a period of 670.8 d, bunched in mean anomaly like the bodies of `swarm.eccentric`. The bunch is put in.
held      Debris whose orbits are locked to an eccentric planet of 5 Jupiter masses: planet and debris share the period (`same_period`, orbit
          of the planet with e = 0.6), or the planet needs twice as long (`two_to_one`, e = 0.4). The bunch follows from the gravity of the
          planet. It was calculated by following massless bodies for 4000 years, and then the grains they release, which light
          pressure pushes outwards. data/j060604_held_debris.npz holds the resulting distances from the star.
"""
from functools import lru_cache

import numpy as np
from scipy.signal import resample

from ..config import data
from .observations import CENTRES, NEAR_INFRARED, SPHEREX, Cycle, planck, response, star
from .swarm import ANOMALIES, ECCENTRICITIES, HARMONICS, ORBIT, PHASES, bunch, eccentric_anomaly, shares

LARGEST = 1000.0  # micron
STAR_TEMPERATURE = 5850.0
SHORT = ((0.40, 0.65), (0.42, 0.87), (0.64, 1.00), (1.62, 2.41))  # BP, G, RP and the near infrared, micron
MIXED = dict(bunched=("silicate", "carbon"), held=("mixture", "carbon"))  # materials between which the parameter `carbon` divides the area


@lru_cache
def grains(material):
    """Radii (micron), distances (au) and the light of 1 au2 of grains: infrared [47 rows, radius, distance] in mJy, then short-wave light
    [4 bands, radius, distance] as a share of the star."""
    with np.load(data("j060604_grains.npz")) as f:
        radius, wavelength, distance = f["radius_um"], np.log(f["wavelength_um"]), f["distance_au"]
        absorption, scattering, temperature = (f[f"{name}_{material}"].astype(float) for name in ("absorption", "scattering", "temperature"))
    efficiency = lambda table, i, w: np.interp(np.log(w), wavelength, table[i])
    infrared, short = np.empty((4 + len(SPHEREX), len(radius), len(distance))), np.empty((4, len(radius), len(distance)))
    for i in range(len(radius)):
        heat = lambda w: efficiency(absorption, i, w)[:, None] * planck(w[:, None], temperature[i])
        for b in range(len(CENTRES)):
            w, weight = response(b)
            infrared[b, i] = weight @ heat(w)
        infrared[4:, i] = heat(SPHEREX)
        for b, limits in enumerate(SHORT):
            w = np.linspace(*limits, 25)
            photons = planck(w, STAR_TEMPERATURE) / w
            short[b, i] = efficiency(scattering, i, w) @ photons / photons.sum() / (4 * np.pi * distance**2)
        short[3, i] += np.mean(heat(NEAR_INFRARED) / star(NEAR_INFRARED)[:, None], axis=0)
    return radius, distance, np.concatenate([infrared, short])


def cycle(light, periods=1):
    return Cycle(light[:-4], light[-4:], periods)


@lru_cache
def distances():
    """Harmonics of the distribution of distances along an orbit: [harmonic, distance, eccentricity]."""
    distance = grains("silicate")[1]
    waves = np.cos(HARMONICS[:, None] * ANOMALIES) / len(ANOMALIES) * np.where(HARMONICS > 0, 2, 1)[:, None]
    out = np.zeros((len(HARMONICS), len(distance), len(ECCENTRICITIES)))
    for k, e in enumerate(ECCENTRICITIES):
        x = np.log(ORBIT * (1 - e * np.cos(eccentric_anomaly(e, ANOMALIES))) / distance[0]) / np.log(distance[1] / distance[0])
        i = np.maximum(x, 0).astype(int)
        for j, wave in enumerate(waves):
            out[j, :, k] = np.bincount(i, wave * (1 - (x - i)), len(distance)) + np.bincount(i + 1, wave * (x - i), len(distance))
    return out


def bunched(p):
    """`area`: total cross-section (au2); `smallest`: radius of the smallest grains (micron); `carbon`: share of the area in carbon grains."""
    radius = grains("silicate")[0]
    step = np.log(radius[1] / radius[0])
    area = radius**-0.5 * np.clip(np.log(radius / p["smallest"]) / step + 0.5, 0, 1) * (radius <= LARGEST)  # of each interval of the radius
    silicate, carbon = (np.einsum("bsr,s->br", grains(m)[2], area / area.sum()) for m in MIXED["bunched"])
    light = p["area"] * ((1 - p["carbon"]) * silicate + p["carbon"] * carbon)
    return cycle(light @ (distances() @ shares(p) * bunch(p["width"])[:, None]).T @ PHASES)


@lru_cache
def held_light(case):
    """Light of 1 au2 of debris: [material, row, size, life, eccentricity, phase]. The last size stands for bodies that light does not move."""
    with np.load(data("j060604_held_debris.npz")) as f:
        size, life, eccentricity = f["radius_um"], f["life"], f["eccentricity"]
        released, bodies, number = f[f"{case}_grains"] / 65535, f[f"{case}_bodies"] / 65535, f[f"{case}_number"]
    large = np.geomspace(42, LARGEST, 6)
    out = []
    for material in MIXED["held"]:
        radius, _, light = grains(material)
        x = np.log(np.r_[size, large] / radius[0]) / np.log(radius[1] / radius[0])
        i = x.astype(int)
        light = light[:, i] * (1 - (x - i))[:, None] + light[:, i + 1] * (x - i)[:, None]
        small = np.einsum("bsr,slepr->bslep", light[:, :len(size)], released, optimize=True)
        rest = np.einsum("bsr,s,epr->bep", light[:, len(size):], large**-0.5 / (large**-0.5).sum(), bodies, optimize=True)
        out.append(np.concatenate([small, np.repeat(rest[:, None, None], len(life), axis=2)], axis=1))
    return size, life, eccentricity, number, np.array(out)


def held(p, case):
    """`eccentricity`, `spread`: normal distribution of the present eccentricities of the debris; `life`: of the smallest grains, in orbits
    of the debris, longer for larger ones as the root of the radius; `in_step`: share of the debris that is still locked to the planet."""
    size, life, eccentricity, number, light = held_light(case)
    share = np.exp(-0.5 * ((eccentricity - p["eccentricity"]) / p["spread"]) ** 2) * number
    edges = np.r_[size[0] ** 1.5 / size[1] ** 0.5, np.sqrt(size[1:] * size[:-1]), (size[-1] * 42) ** 0.5, LARGEST]
    lower = np.maximum(edges[:-1], p["smallest"])
    area = lower**-0.5 - np.maximum(edges[1:], lower) ** -0.5
    x = np.interp(np.log(p["life"] * np.sqrt(size / p["smallest"])), np.log(life), np.arange(len(life)))
    weight = np.maximum(0, 1 - abs(np.append(x, 0)[:, None] - np.arange(len(life))))  # between the lives that were calculated
    weight = weight * (p["area"] * area / area.sum())[:, None]
    weight = np.multiply.outer(np.multiply.outer([1 - p["carbon"], p["carbon"]], weight), share / share.sum())
    light = np.einsum("msle,mbslep->bp", weight, light, optimize=True)
    light = p["in_step"] * light + (1 - p["in_step"]) * light.mean(1, keepdims=True)
    periods = light.shape[1] // 24
    return cycle(resample(light, 192 * periods, axis=1), periods)
