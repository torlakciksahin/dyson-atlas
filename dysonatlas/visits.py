"""Half-yearly means of NEOWISE light curves, compared with neighbouring stars.

NEOWISE observed every star for about a day each half-year from 2013 December to 2024. Neighbours of similar brightness share the noise and the
calibration errors, so their median is subtracted from every visit.
"""
import numpy as np
import pandas as pd

MIN_VISITS = 9  # a light curve with fewer half-years is not used


def align(visits):
    """Half-years counted from the mean season of the star, so that no two visits are averaged."""
    own = visits.year[~visits.is_neighbour]
    phase = 2 * np.pi * 2 * (own if len(own) else visits.year)
    season = np.angle(np.exp(1j * phase).mean()) / (2 * np.pi)
    return visits.assign(half_year=np.round(visits.year * 2 - season).astype(int))


def residuals(visits, band):
    """Visits of a star (column 0) and its neighbours, without their medians and the change they share."""
    visits = visits.groupby(["object", "is_neighbour", "half_year"], as_index=False)[[band, band + "_error"]].mean()
    long_enough = visits.groupby("object").half_year.transform("size") >= MIN_VISITS
    v = visits[long_enough].assign(column=lambda t: t.object.where(t.is_neighbour, 0))
    magnitude = v.pivot(index="half_year", columns="column", values=band)
    error = v.pivot(index="half_year", columns="column", values=band + "_error")
    magnitude -= magnitude.median()
    if 0 not in magnitude:
        return None, None
    # each neighbour is compared with the others only: inside its own median it would look steadier than the star
    others = {k: magnitude.drop(columns=list({0, k})).median(axis=1) for k in magnitude}
    return magnitude - pd.DataFrame(others), error
