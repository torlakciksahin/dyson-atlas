"""Stars for the tests, chosen from the data and not by name."""
import pandas as pd

from dysonatlas import pipelines
from dysonatlas.config import DATA
from dysonatlas.status import class_of


def of_class(kind, place=0):
    """A star of the vetting sample with this class, below 6500 K and with little extinction like most comparison stars; brightest at 12 micron first."""
    stars = pd.read_csv(DATA / "status/stars.csv").query("group == 'star' and teff < 6500 and A0 < 0.4").set_index("star")
    sets = pd.read_csv(DATA / "status/class_sets.csv").query("mode == 'map'")
    kinds = sets[sets.star.isin(stars.index)].groupby("star").apply(class_of, include_groups=False)
    return stars.W3[kinds.index[kinds == kind]].sort_values().index[place]


def measured(kind, place=0):
    """The same star, ready for the fits."""
    return pipelines.make(of_class(kind, place))[0]
