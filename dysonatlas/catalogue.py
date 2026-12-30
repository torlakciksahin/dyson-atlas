"""One table of the 103 stars of the vetting sample with the values quoted in the paper.

    python -m dysonatlas.catalogue

Output: catalogue.csv. `category` is Dyson sphere candidate, warm-excess source, ambiguous or natural origin. The temperatures and the infrared fraction
f = L_IR / L_star belong to the class of the star (one blackbody in class I, two in class II; for unclassified stars two); `f_low` and `f_high` are the
68 per cent range. `chance_product` is N p_radio, the expected number of unrelated red sources at the position times the probability of the radio
measurement; `chance_product_95` is its 95 per cent upper limit. Both are corrected for the share of the star in the 12 micron light.
"""
import argparse

import pandas as pd

from .config import earlier, results
from .outcome import listed, temperatures

SWARM = {"I": "single-temperature", "II": "multi-temperature"}
ORDER = ["Dyson sphere candidate", "warm-excess source", "ambiguous", "natural origin"]


def table():
    chance = pd.read_csv(earlier("status.csv")).set_index("star")
    high = chance.chance_product_high * chance.starlight_factor
    rows = []
    for r in listed().itertuples():
        (cool, *warm), f, low, f_high = temperatures(r)
        rows.append(dict(star=r.star, designation=r.name, source_id=r.source_id, ra=r.ra, dec=r.dec, category=r.category, spectrum=SWARM.get(r.infrared_class, "unclassified"), G=r.G, distance_pc=r.distance_pc,
                         teff=r.teff, A0=r.A0, T_cool=cool, T_warm=warm[0] if warm else None, f=f, f_low=low, f_high=f_high, chance_product=chance.chance_product_corrected[r.star], chance_product_95=high[r.star], reason=r.reason.replace("class II", "multi-temperature")))
    d = pd.DataFrame(rows)
    d["category"] = pd.Categorical(d.category, ORDER, ordered=True)
    return d.sort_values(["category", "f"], ascending=[True, False])


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    d = table()
    d.to_csv(results("catalogue.csv"), index=False)
    print(d.groupby(["category", "spectrum"], observed=True).size().to_string())
    print(d[d.category.isin(ORDER[:2])].drop(columns=["designation", "source_id", "reason"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
