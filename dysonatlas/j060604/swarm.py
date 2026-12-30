"""Models of J060604 in which many bodies share the period of 670.8 d, and the sinusoid used as a reference.

eccentric   Grey spheres on eccentric orbits, bunched in mean anomaly. A sphere absorbs, radiates and reflects evenly. The light does not
            depend on what the spheres are: large debris and the elements of a swarm give the same curve.
collectors  Flat collectors on one circular orbit, bunched along it, that always face the star and radiate from the lit side.
            They have a free temperature; a black plate on this orbit would have 392 K.
sinusoid    A warm area that varies as a sinusoid, with reflected light of free strength. It is a description without physics.
"""
from functools import lru_cache

import numpy as np

from .observations import AU, DISTANCE, FAR_FLUX, LUMINOSITY, SOLAR_LUMINOSITY, STAR, STEFAN_BOLTZMANN, blackbody, grey

ORBIT = 1.4586  # au, semi-major axis for 670.8 d and 0.92 solar masses
SPHERE_TEMPERATURE = (LUMINOSITY * SOLAR_LUMINOSITY / (16 * np.pi * STEFAN_BOLTZMANN * (ORBIT * AU) ** 2)) ** 0.25  # K, of a sphere at this distance
ECCENTRICITIES = np.linspace(0, 0.97, 50)
HARMONICS = np.arange(9)
PHASES = np.cos(HARMONICS[:, None] * np.arange(192) * 2 * np.pi / 192)
ANOMALIES = (np.arange(512) + 0.5) * 2 * np.pi / 512  # mean anomaly


def eccentric_anomaly(eccentricity, anomaly):
    """Kepler's equation for mean anomalies from -pi to 2 pi."""
    x = anomaly + eccentricity * np.sin(anomaly)
    for _ in range(60):
        x = x - (x - eccentricity * np.sin(x) - anomaly) / (1 - eccentricity * np.cos(x))
    return x


@lru_cache
def one_sphere():
    """Harmonics of the light and of 1/distance^2 along the orbit of one sphere, for each of ECCENTRICITIES (last axis)."""
    waves = np.cos(HARMONICS[:, None] * ANOMALIES) / len(ANOMALIES) * np.where(HARMONICS > 0, 2, 1)[:, None]
    r = [1 - e * np.cos(eccentric_anomaly(e, ANOMALIES)) for e in ECCENTRICITIES]  # distance in units of the semi-major axis
    return np.stack([blackbody(SPHERE_TEMPERATURE / np.sqrt(x)) @ waves.T for x in r], -1), np.stack([waves @ x**-2.0 for x in r], -1)


def bunch(width):
    """How much a normal distribution of the phases (width in rad) weakens each harmonic."""
    return np.exp(-0.5 * (HARMONICS * width) ** 2)


def shares(p):
    """Share of the bodies at each of ECCENTRICITIES for a normal distribution."""
    share = np.exp(-0.5 * ((ECCENTRICITIES - p["eccentricity"]) / max(p["spread"], 0.012)) ** 2)
    return share / share.sum()


def eccentric(p):
    """`area`: total cross-section (au2); `eccentricity`, `spread`: mean and standard deviation of a normal distribution."""
    light, nearness = one_sphere()
    heat = (1 - p["reflectance"]) * p["area"] * (light @ shares(p)) * bunch(p["width"]) @ PHASES
    starlight = p["area"] / (4 * np.pi * ORBIT**2) * (nearness @ shares(p)) * bunch(p["width"]) @ PHASES
    heat[:-1] += p["reflectance"] * starlight * STAR[:, None]  # grey spheres reflect in the infrared too
    return grey(heat, p["reflectance"] * starlight)


FACING = np.array([1 / np.pi, 0.5] + [(2 / np.pi) * (-1) ** (j // 2 + 1) / (j * j - 1) if j % 2 == 0 else 0 for j in HARMONICS[2:]])  # harmonics of max(0, cos x)


def collectors(p):
    """`area`: total surface (au2) on the orbit seen edge-on; it is larger by 1/sin i at an inclination i. Reflected starlight follows
    from the energy balance: what is not absorbed and radiated is reflected, below 2.5 micron."""
    view = FACING * bunch(p["width"]) @ PHASES
    heat = p["area"] * blackbody(p["temperature"])[:, None] * view
    radiated = p["area"] / (np.pi * DISTANCE**2) * STEFAN_BOLTZMANN * p["temperature"] ** 4 / FAR_FLUX
    return grey(heat, p["reflectance"] / (1 - p["reflectance"]) * radiated * view)


def sinusoid(p):
    """`area`: mean warm area (au2); `variation`: its semi-amplitude as a share of the mean; `reflectance`: semi-amplitude in G as a share of the star."""
    return grey(p["area"] * blackbody(p["temperature"])[:, None] * (1 + p["variation"] * PHASES[1]), p["reflectance"] * PHASES[1])
