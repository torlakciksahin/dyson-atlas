"""Model of J060604: a dust ring almost perpendicular to the orbit of a close, eccentric pair of equal stars.

The pair makes the plane of the ring swing with a period of 670.8 d, so that we see its faces more or less openly. The ring turns as
one body, is opaque, radiates like a black surface and reflects starlight below 2.5 micron. The dust remembers the mean light over an
orbit of the pair. The two faces are flat, or rise outwards.

The size of the ring, the eccentricity and separation of the pair, the largest tilt and the slope of the faces were chosen from a grid
(`Shape`). The width, the direction to the observer, the phase and the reflectance are fitted.
"""
from functools import lru_cache
from math import cos, pi, sin, sqrt
from typing import NamedTuple

import numpy as np
from scipy.signal import resample

from .observations import LUMINOSITY, STEFAN_BOLTZMANN, blackbody, grey
from .swarm import eccentric_anomaly

MASS = 0.96  # of each star, solar masses
GM = 4 * pi**2 * MASS  # au3/yr2
YEAR = 365.25
SOLAR_CONSTANT = 1361.0  # W/m2 at 1 au
STAR_RADIUS = 0.0047  # au
RADII, AZIMUTHS = 9, 48  # surface elements of a face
PHASES, FINE, PAIR_PHASES = 48, 192, 32  # steps of the 670.8-d cycle that are calculated and interpolated, and of the orbit of the pair


class Shape(NamedTuple):
    radius: float  # of the middle of the ring, au
    eccentricity: float  # of the pair
    separation: float  # semi-major axis of the pair, au; it gives the swing its period
    tilt: float  # of the ring axis from the long axis of the pair at the start, degrees
    speed: float  # at the start, in units of the circular speed; chosen so that the ring stays round
    slope: float  # rise of the faces per unit of radius


def pair(shape, steps):
    """Positions of the first star at equal times; the second is opposite."""
    e = shape.eccentricity
    x = eccentric_anomaly(e, 2 * np.pi * (np.arange(steps) + 0.5) / steps)
    return 0.5 * shape.separation * np.c_[np.cos(x) - e, np.sqrt(1 - e**2) * np.sin(x), 0 * x]


def axis_history(shape, years, steps=300):
    """Direction of the angular momentum of a body on the ring once per orbit of the pair, from its orbit around both stars (leapfrog)."""
    pair_period = sqrt(shape.separation**3 / (2 * MASS))
    dt, stars = pair_period / steps, pair(shape, steps)[:, :2].tolist()
    v = sqrt(2 * GM / shape.radius) * shape.speed
    x, y, z, tilt = 0.0, shape.radius, 0.0, np.radians(shape.tilt)
    u, v, w = -sin(tilt) * v, 0.0, cos(tilt) * v
    out = []
    for _ in range(int(years / pair_period)):
        out.append((y * w - z * v, z * u - x * w, x * v - y * u))
        for a, b in stars:
            x, y, z = x + 0.5 * dt * u, y + 0.5 * dt * v, z + 0.5 * dt * w
            p = GM / ((x - a) ** 2 + (y - b) ** 2 + z * z) ** 1.5
            q = GM / ((x + a) ** 2 + (y + b) ** 2 + z * z) ** 1.5
            u, v, w = u - dt * (p * (x - a) + q * (x + a)), v - dt * (p * (y - b) + q * (y + b)), w - dt * (p + q) * z
            x, y, z = x + 0.5 * dt * u, y + 0.5 * dt * v, z + 0.5 * dt * w
    axis = np.array(out)
    return pair_period * YEAR, axis / np.linalg.norm(axis, axis=1)[:, None]


@lru_cache
def swing(shape, years=6.0):
    """Period of the swing (d) and the ring axis at PHASES equal steps of it. The small motion within one orbit of the ring is averaged out."""
    step, axis = axis_history(shape, years)
    n = max(1, round(sqrt(shape.radius**3 / (2 * MASS)) * YEAR / step))
    axis = np.stack([np.convolve(a, np.ones(n) / n, "valid") for a in axis.T], -1)
    time, side = np.arange(len(axis)) * step, axis[:, 1]
    up = np.flatnonzero((side[:-1] < 0) & (side[1:] >= 0))
    crossings = time[up] - side[up] / (side[up + 1] - side[up]) * step
    period = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    axis = np.stack([np.interp(np.arange(PHASES) * period / PHASES, time, a) for a in axis.T], -1)
    return period, axis / np.linalg.norm(axis, axis=1)[:, None]


def face(shape, width, axis):
    """Centres, outward normals and areas (au2) of the elements of the face on the side of `axis`."""
    inner = shape.radius * (1 - width / 2)
    r = inner + shape.radius * width * (np.arange(RADII) + 0.5) / RADII
    angle = np.arange(AZIMUTHS) * 2 * np.pi / AZIMUTHS
    first = np.cross(axis, [0.31, 0.5, 0.81])
    first /= np.linalg.norm(first)
    outwards = np.cos(angle)[:, None] * first + np.sin(angle)[:, None] * np.cross(axis, first)
    centre = r[:, None, None] * outwards + shape.slope * (r - inner)[:, None, None] * axis
    stretch = np.sqrt(1 + shape.slope**2)
    normal = np.broadcast_to((axis - shape.slope * outwards) / stretch, centre.shape)
    area = np.repeat(r * shape.radius * width / RADII * 2 * np.pi / AZIMUTHS * stretch, AZIMUTHS)
    return centre.reshape(-1, 3), normal.reshape(-1, 3), area


def received(centre, normal, stars):
    """Starlight on each element (W/m2), averaged over the orbit of the pair."""
    total = 0
    for sign in (1, -1):
        d = sign * stars - centre[:, None]
        total = total + np.maximum((d * normal[:, None]).sum(-1), 0) / np.linalg.norm(d, axis=-1) ** 3
    return SOLAR_CONSTANT * LUMINOSITY / 2 * total.mean(-1)


@lru_cache(maxsize=8)
def surface(shape, width):
    """Normals, areas and received starlight of all elements of both faces at every phase of the swing."""
    stars, out = pair(shape, PAIR_PHASES), []
    for axis in swing(shape)[1]:
        sides = [face(shape, width, side * axis) for side in (1, -1)]
        centre, normal, area = (np.concatenate(x) for x in zip(*sides))
        out.append((normal, area, received(centre, normal, stars)))
    return [np.array(x) for x in zip(*out)]


def view(p):
    """Unit vector towards the observer. The pair moves in the plane x-y, with its long axis along x."""
    return np.array([np.cos(p["latitude"]) * np.cos(p["longitude"]), np.cos(p["latitude"]) * np.sin(p["longitude"]), np.sin(p["latitude"])])


def ring(p, shape):
    """`width`: of the ring in units of its radius; `longitude`, `latitude`: direction to the observer (rad)."""
    normal, area, light = surface(shape, p["width"])
    seen = area * np.maximum(normal @ view(p), 0)
    temperature = ((1 - p["reflectance"]) * np.maximum(light, 20) / STEFAN_BOLTZMANN) ** 0.25
    heat = np.stack([blackbody(t) @ a for t, a in zip(temperature, seen)], -1)
    reflected = p["reflectance"] * (seen * light).sum(1) / (np.pi * SOLAR_CONSTANT * LUMINOSITY)
    return grey(resample(heat, FINE, axis=1), resample(reflected, FINE))


def hidden(p, shape):
    """How deep (au) a star lies behind the ring at worst; zero if we always see both stars."""
    direction, stars, deepest = view(p), pair(shape, 24), 0.0
    for axis in swing(shape)[1]:
        openness = axis @ direction
        axis, openness = axis * np.sign(openness), abs(openness) + 0.02
        for star in (stars, -stars):
            height = star @ axis
            where = np.linalg.norm(star - height[:, None] / openness * direction, axis=1)  # where the line of sight crosses the middle plane
            inner, outer = (shape.radius * (1 + s * p["width"] / 2) + s * STAR_RADIUS / openness for s in (-1, 1))
            deepest = max(deepest, np.where(height < 0, np.minimum(where - inner, outer - where), 0).max())
    return deepest
