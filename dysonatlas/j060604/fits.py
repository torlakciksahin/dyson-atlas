"""The models with the limits of their parameters and a start near the best version of each, and the fits.

The starts, the size and shape of the rings, and the mass and orbit of the planet come from wide searches that are not repeated here.
"""
from functools import partial

from .debris import bunched, held
from .observations import INFRARED, Observations, chi_squared, fit, semi_amplitude
from .ring import Shape, ring
from .swarm import collectors, eccentric, sinusoid

FLAT = Shape(radius=0.18, eccentricity=0.75, separation=0.0524667, tilt=40, speed=1.0, slope=0.0)
G_AMPLITUDE = 0.81, 0.08  # semi-amplitude in G and its error, per cent
RISING = Shape(radius=0.26, eccentricity=0.65, separation=0.0968830, tilt=22, speed=0.97, slope=0.21)

COOL = dict(cool_area=(0, 100), cool_temperature=(100, 450))
SHARED = dict(phase=(-3.4, 3.4), reflectance=(0, 0.95))
BODIES = dict(area=(1e-3, 50), eccentricity=(0, 0.95), spread=(0.012, 0.5), phase=(-3.4, 3.4))
GRAINS = dict(smallest=(0.7, 30), carbon=(0, 1))
HELD = dict(spread=(0.05, 0.5), life=(0.06, 2), in_step=(0.05, 1), **GRAINS, **COOL)
RING = dict(width=(0.05, 1), longitude=(-1.6, 4.8), latitude=(-1.6, 1.6), **SHARED, **COOL)

# name: the model, the limits of its parameters, the start
MODELS = {
    "sinusoid": (sinusoid, dict(area=(1e-4, 20), variation=(0, 1), temperature=(200, 1500), **SHARED, **COOL),
                 dict(area=0.05, variation=0.56, temperature=553, phase=-0.08, reflectance=0.008, cool_area=1.6, cool_temperature=267)),
    "eccentric orbits": (eccentric, dict(BODIES, width=(0.05, 4), reflectance=(0, 0.95)),
                         dict(area=2.1, eccentricity=0.6, spread=0.18, width=1.6, phase=-0.08, reflectance=0.22)),
    "debris grains, bunch put in": (bunched, dict(BODIES, width=(0.05, 4), **GRAINS),
                                    dict(area=2.1, eccentricity=0.6, spread=0.17, width=1.6, phase=-0.08, smallest=1.5, carbon=0.4)),
    "debris held by a planet, same period": (partial(held, case="same_period"), dict(BODIES, **HELD),
                                             dict(area=1.9, eccentricity=0.31, spread=0.25, phase=2.76, smallest=1.0, carbon=0.78, life=1.6, in_step=0.55, cool_area=1.2, cool_temperature=219)),
    "debris held by a planet, 2:1 resonance": (partial(held, case="two_to_one"), dict(BODIES, **{**HELD, "phase": (-6.8, 6.8)}),
                                               dict(area=2.1, eccentricity=0.75, spread=0.06, phase=5.98, smallest=1.6, carbon=0.8, life=1.2, in_step=0.76, cool_area=1.2, cool_temperature=226)),
    "star-facing collectors": (collectors, dict(area=(1e-3, 20), width=(0.05, 4), temperature=(200, 1500), **SHARED, **COOL),
                               dict(area=0.16, width=1.4, temperature=550, phase=-0.08, reflectance=0.32, cool_area=1.6, cool_temperature=267)),
    "precessing ring, flat faces": (partial(ring, shape=FLAT), RING,
                                    dict(width=0.56, longitude=0.24, latitude=0.50, phase=0.40, reflectance=0.30, cool_area=1.5, cool_temperature=268)),
    "precessing ring, rising faces": (partial(ring, shape=RISING), RING,
                                      dict(width=0.20, longitude=3.30, latitude=-0.87, phase=0.17, reflectance=0.33, cool_area=1.5, cool_temperature=276)),
}


# only for the fits with all measurements of detector 4: eccentric orbits with the steady cool component that the other models have
_model, _limits, _start = MODELS["eccentric orbits"]
MORE = {**MODELS, "eccentric orbits, steady cool component": (_model, {**_limits, **COOL}, dict(_start, eccentricity=0.79, spread=0.02, area=1.2, cool_area=1.4, cool_temperature=243))}


def one(name, all_detector_4=False, scatter=0.0):
    """The row of the table and the parameters of one model."""
    model, limits, start = MORE[name]
    p, parts = fit(Observations(all_detector_4, scatter), model, limits, start)
    light = model(p)
    _, g, _, near_infrared = 100 * semi_amplitude(light.short, light.periods)
    row = dict(model=name, chi2=round(chi_squared(parts), 2), chi2_infrared=round(chi_squared(parts, INFRARED), 2), fitted=len(p),
               g_semi_amplitude_percent=round(g, 4), near_infrared_semi_amplitude_percent=round(near_infrared, 4))
    if all_detector_4:  # G was fitted transit by transit, so its semi-amplitude is added to those in BP, RP and at 1.6 to 2.4 micron
        row["chi2_grey_light"] = round(chi_squared(parts, ["semi-amplitudes"]) + ((g - G_AMPLITUDE[0]) / G_AMPLITUDE[1]) ** 2, 2)
    return row, p
