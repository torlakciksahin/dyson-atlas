"""Where every star of the selection ends: unexplained, ambiguous, natural origin, or rejected during the inspection.

`dysonatlas.selection` says which stars meet the criteria and `dysonatlas.status` gives the 103 stars of the vetting sample their status. This program
puts the two together. Variability is no reason to leave a star out. Every star that meets the other criteria and shows no sign of youth
must have either a status or a line in data/rejected.csv, which gives the step at which it was rejected and the reason:

  B  not a dwarf                          E  chance alignment not excluded
  C  natural origin                       F  dust or ice feature in the infrared spectrum
  D  no source at the star

The program stops with an error if a star has neither, or both.

    python -m dysonatlas.outcome

Output: outcome.csv, one row per star. `selections` says where the star was found, `place` where it ended, `fails` which of the criteria a star
with a status does not meet. `selections` is empty for ten stars that were added to the vetting sample although they miss one to three criteria.
"""
import argparse

import numpy as np
import pandas as pd

from .config import data, earlier, results
from .selection import LIMITS, MATCH_RADIUS, chance, criteria, load, strict

WARM = 0.3  # W1-W2 in mag; an unexplained source that is redder is a warm-excess source, because its excess reaches 4.6 micron
STEPS = dict(B="not a dwarf", C="natural origin", D="no source at the star", E="chance alignment not excluded", F="dust or ice feature in the infrared spectrum")


def listed(*statuses):
    """The stars of the vetting sample, in the order of status.csv, with their catalogue values and temperatures."""
    d = pd.read_csv(earlier("status.csv"), dtype={"source_id": "int64"})
    d = d[(d.group == "star") & d.status.isin(statuses or d.status.unique())]
    for name in ("stars", "temperatures"):
        t = pd.read_csv(data(f"status/{name}.csv")).set_index("star")
        d = d.join(t.drop(columns=[c for c in t if c in d]), on="star")
    c = pd.read_csv(data("status/chance.csv")).set_index("star")[["position_offset", "position_error", "position_u95"]]
    d = d.join(c, on="star").reset_index(drop=True)
    d["category"] = category(d)
    return d


def category(d):
    """The unexplained sources are Dyson sphere candidates or, with a red W1-W2, warm-excess sources. The others keep their status."""
    light = pd.read_parquet(data("status/photometry.parquet")).set_index("source_id")
    red = (light.w1mpro - light.w2mpro).reindex(d.source_id).values > WARM
    return np.where(d.status != "unexplained", d.status, np.where(red, "warm-excess source", "Dyson sphere candidate"))


def temperatures(r):
    """Temperatures and infrared fraction that belong to the class of a star. Without a class, those of two blackbodies."""
    if r.infrared_class == "I":
        return [r.one_T], r.one_f, r.one_f_lo, r.one_f_hi
    return [r.two_Tcool, r.two_Twarm], r.two_f, r.two_f_lo, r.two_f_hi


def place(status, step):
    """Where a star ended. Both or neither is a fault of the tables."""
    if status and step:
        return "two places"
    return status or (f"rejected at step {step}: {STEPS[step]}" if step else "no place")


def table():
    stars = load()
    met = criteria(stars)
    first, wide = strict(stars, met) & met["product"], met.all(axis=1)
    varying = met.drop(columns="steady").all(axis=1) & ~met.steady
    # a star without a position is listed if it would pass with a position good to 0.5 arcsec; its own product rests on the largest area
    if_measured = chance(stars.assign(position_u95=stars.position_u95.fillna(MATCH_RADIUS)))[1] < LIMITS["product"]
    unmeasured = met.drop(columns=["steady", "measured", "product"]).all(axis=1) & if_measured & ~met.measured
    names = ["strict", "relaxed", "variable", "position or variability not measured"]
    where = pd.Series([", ".join(n for n, x in zip(names, row) if x) for row in zip(first, wide, varying, unmeasured)], stars.index)
    status = pd.read_csv(earlier("status.csv"), dtype={"source_id": "int64"}).query("group == 'star'").set_index("source_id")
    out = pd.read_csv(data("rejected.csv"), dtype={"source_id": "int64"}).set_index("source_id")
    wanted = stars.index[((where != "") & stars.caution.isna()) | stars.index.isin(status.index)]
    ids = [*wanted, *status.index[~status.index.isin(stars.index)]]
    rows = []
    for i in ids:
        known = i in stars.index
        state, step = status.status.get(i, ""), out.step.get(i, "")
        rows.append(dict(star=status.star.get(i, ""), name=stars.name[i] if known else "", source_id=i, selections=(where[i] if stars.caution.isna()[i] else "") if known else "not among the fitted stars", place=place(state, step),
                         infrared_class=status.infrared_class.get(i, ""), reason=status.reason.get(i) if state else out.reason.get(i, ""),
                         fails="" if not known or where[i] and stars.caution.isna()[i] else ", ".join([*met.columns[~met.loc[i].astype(bool)], *(["sign of youth"] if stars.caution.notna()[i] else [])])))
    return pd.DataFrame(rows)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    d = table()
    d.to_csv(results("outcome.csv"), index=False)
    print(d.groupby(["selections", "place"]).size().to_string())
    print("\nstars with a status that miss a criterion:")
    print(d[d.fails != ""][["star", "place", "fails"]].to_string(index=False))
    wrong = d[d.place.isin(["no place", "two places"])]
    if len(wrong):
        raise SystemExit("stars without one clear place: " + "; ".join(f"{r.name} ({r.place})" for r in wrong.itertuples(index=False)))


if __name__ == "__main__":
    main()
