"""One table of all stars that were examined one by one.

    python -m dysonatlas.examined

Output: examined_stars.csv with the vetting sample, the stars rejected at the inspection, the stars set aside because of the limits on chance alignments
and variability (data/set_aside.csv), the stars with high fractional luminosities and the periodic stars. A star can belong to two groups and then has
two rows, whose temperatures and infrared fractions come from different fits.
"""
import argparse

import numpy as np
import pandas as pd

from .config import data, earlier, results

COLUMNS = ["name", "source_id", "ra", "dec", "distance_pc", "group", "outcome", "T_cool", "T_warm", "f", "remarks"]
TEXT = {"source_id": str}


def examined():
    """Every star that was examined one by one: vetted, rejected, set aside, with a high infrared fraction, or periodic."""
    place = pd.read_csv(earlier("outcome.csv"), dtype=TEXT).set_index("source_id")
    vetted = pd.read_csv(earlier("catalogue.csv"), dtype=TEXT).rename(columns={"designation": "name", "category": "outcome", "reason": "remarks"}).assign(group="vetting sample")
    rejected = pd.read_csv(data("rejected.csv"), dtype=TEXT).rename(columns={"reason": "remarks"}).assign(group="inspected, not vetted")
    rejected["outcome"] = rejected.source_id.map(place.place)
    aside = pd.read_csv(data("set_aside.csv"), dtype=TEXT).assign(group="set aside")
    aside["outcome"] = "misses only the limit on " + aside.missed
    aside["remarks"] = aside.remarks.fillna("no indication against it")
    high = pd.read_csv(earlier("high_fraction.csv"), dtype=TEXT).rename(columns={"star": "name", "t1": "T_cool", "t2": "T_warm"}).assign(group="high fractional luminosity", remarks="")
    high["outcome"] = np.where(high.kept, "in Table 7 of the paper", "needs material above 1000 K")
    periodic = pd.read_csv(data("periodic_list.csv"), dtype=TEXT).assign(group="periodic infrared excess", outcome="in Table 8 of the paper")
    periodic["remarks"] = "period " + periodic.period_d.astype(str) + " d"
    d = pd.concat([t.reindex(columns=COLUMNS) for t in (vetted, high, periodic, aside, rejected)], ignore_index=True)
    places = pd.concat([pd.read_parquet(data("tested_stars.parquet"), columns=["source_id", "ra", "dec"]).astype(TEXT), pd.read_csv(data("high_fraction_photometry.csv"), dtype=TEXT)[["source_id", "ra", "dec"]]])
    places = places.drop_duplicates("source_id").set_index("source_id")
    for c in ("ra", "dec"):
        d[c] = d[c].fillna(d.source_id.map(places[c])).round(6)
    return d.assign(distance_pc=d.distance_pc.round(0), T_cool=d.T_cool.round(0), T_warm=d.T_warm.round(0), f=d.f.round(4))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    d = examined()
    d.to_csv(results("examined_stars.csv"), index=False, lineterminator="\n")
    print(d.groupby("group", sort=False).size().to_string(), f"\n{d.source_id.nunique()} different stars")


if __name__ == "__main__":
    main()
