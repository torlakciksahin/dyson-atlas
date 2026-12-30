"""Look up a star of the survey, or fit your own star in the same way.

    python -m dysonatlas.star NAME                     what we measured and why the star has its category (NAME: J and the first digits)
    python -m dysonatlas.star NUMBER                   the same by Gaia DR4 number
    python -m dysonatlas.star --fit my_stars.csv       infrared fraction and temperatures of your own stars

--fit needs the columns star, phot_bp_mean_mag, phot_g_mean_mag, phot_rp_mean_mag, j_m_2mass, h_m_2mass, k_m_2mass, w1mpro, w2mpro, w3mpro and w4mpro.
Leave a field empty if a band was not measured; at least six bands are needed, among them W3 or W4.
Optional: parallax (mas), a_v and a_v_error (extinction in mag, otherwise 0.1 +- 0.1), and w1sigmpro to w4sigmpro. The fit is that of Table 7 of the paper, a dwarf photosphere plus one or two blackbodies of up to 1000 K, written to own_stars.csv. It always
finds the best excess, also for a star without one, so compare `chi2` with `chi2_no_excess`. It does not tell whether the light belongs to the star: check
images and neighbours first.
"""
import argparse

import numpy as np
import pandas as pd

from . import high_fraction
from .config import data, results
from .examined import examined


def show(row):
    print("\n".join(f"  {k:<24}{v}" for k, v in row.items() if pd.notna(v) and v != ""), "\n")


def look_up(key):
    """Print what the tables hold on a star. Returns the number of entries."""
    key, found = key.strip().replace("Gaia DR4 ", ""), 0
    fields = {"tested_stars.parquet": "one of the 26,064 tested stars", "selection.parquet": "one of the 7950 fitted stars"}
    d = examined()
    hits = d[(d.source_id == key) | (d.name.str.startswith(key) if key.startswith("J") else False)]
    for _, r in hits.iterrows():
        show(r)
    stars = set(hits.source_id)
    for name, label in fields.items():
        t = pd.read_parquet(data(name))
        t["source_id"] = t.source_id.astype(str)
        chosen = t.source_id.isin(stars | {key}) | (t.name.str.startswith(key) if key.startswith("J") and "name" in t else False)
        for _, r in t[chosen].iterrows():
            print(label)
            show(r)
            found += 1
    if not len(hits) + found:
        print(f"{key} is not among the stars in this repository. Stars without a clear excess are not listed one by one.")
    return len(hits) + found


def own(table):
    """The fit of Table 7 for other stars."""
    d = table.copy()
    needed = ["star", *high_fraction.COLUMNS]
    if missing := [c for c in needed if c not in d]:
        raise SystemExit("missing columns: " + ", ".join(missing))
    for c, value in {"source_id": "", "left_out": "", "parallax": np.nan, "a_v": 0.1, "a_v_error": 0.1, **{f"w{i}sigmpro": 0.03 for i in range(1, 5)}}.items():
        d[c] = d[c].fillna(value) if c in d else value
    rows = []
    for _, s in d.iterrows():
        s["w4snr"] = s.w4snr if np.isfinite(s.get("w4snr", np.nan)) else 1.0857 / s.w4sigmpro
        if np.isfinite(s[high_fraction.COLUMNS].astype(float)).sum() < 6 or not np.isfinite(s[["w3mpro", "w4mpro"]].astype(float)).any():
            print(f"{s.star}: at least six bands, among them W3 or W4, are needed")
            continue
        r = high_fraction.fit(s if np.isfinite(s.parallax) else s.where(s.index != "parallax", 1.0))
        rows.append(dict(star=s.star, distance_pc=r["distance_pc"] if np.isfinite(s.parallax) else None, teff=r["teff"], T_1=r["t1"], T_2=r["t2"] or None, f=r["f"], f_low=r["f_low"], f_high=r["f_high"], chi2=r["chi2"], chi2_no_excess=round(high_fraction.bare(s), 2)))
    return pd.DataFrame(rows)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("star", nargs="*", help="name (J......) or Gaia DR4 number")
    a.add_argument("--fit", metavar="FILE", help="CSV file with the photometry of your own stars")
    a = a.parse_args(argv)
    if a.fit:
        d = own(pd.read_csv(a.fit, dtype={"star": str, "source_id": str}))
        d.to_csv(results("own_stars.csv"), index=False, lineterminator="\n")
        print(d.to_string(index=False))
    for key in a.star:
        look_up(key)
    if not (a.star or a.fit):
        print(__doc__)


if __name__ == "__main__":
    main()
