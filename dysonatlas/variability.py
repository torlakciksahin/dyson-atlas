"""Does the infrared light of a star vary?

The scatter of the half-yearly NEOWISE W2 means of a star is compared with the distribution for up to 50 neighbours of the same brightness.

  x  = ln(scatter of the half-yearly means, after subtracting the median of the neighbours)
  q  = (x - x expected at this brightness) / robust scatter of the neighbours around that expectation
  p  = share of the neighbours of all stars together with a q at least as large

A star varies if p < 0.01; 0.01 <= p < 0.05 is called borderline. Neighbours that the Gaia or AllWISE catalogues list as variable, or that
have an infrared excess, are left out. NEOWISE means with neighbours are included for some of the stars (data/neowise_visits.parquet); the values for all stars,
from which the paper counts the variable ones, are in the column p_varies of data/status/light.csv. variability_check.csv compares the two.

    python -m dysonatlas.variability
"""
import argparse

import numpy as np
import pandas as pd

from .config import data, results, seed
from .visits import align, residuals

FEWEST, VARIES, BORDERLINE = 15, 0.01, 0.05


def expected(x, w2):
    """Straight line of ln(scatter) against magnitude, with outliers removed, and the robust scatter about it."""
    keep = np.ones(len(x), bool)
    for _ in range(5):
        line = np.polyfit(w2[keep], x[keep], 1)
        r = x - np.polyval(line, w2)
        width = 1.4826 * np.median(abs(r[keep] - np.median(r[keep])))
        keep = abs(r) < 3 * width
    return line, width


def field(visits, magnitudes):
    """ln(scatter) and magnitude of the star (index 0) and its neighbours."""
    r, _ = residuals(align(visits), "w2")
    if r is None:
        return None, None, None
    sd = r.std().dropna()
    star = visits.object[~visits.is_neighbour].iloc[0]
    w2 = pd.Series({k: magnitudes[star if k == 0 else k] for k in sd.index})
    return r[sd.index], np.log(sd), w2


def score(x, w2, k):
    """q of object k judged against the neighbours (never against the star or itself)."""
    others = [j for j in x.index if j not in (0, k)]
    line, width = expected(x[others].values, w2[others].values)
    return (x[k] - np.polyval(line, w2[k])) / width


def sensitivity(r, w2, null, rng, trials=300):
    """Share of the neighbours that would be called variable (p < 0.01) or at least borderline (p < 0.05) if random scatter were added to them."""
    x = np.log(r.std())
    neighbours = [k for k in r.columns if k != 0]
    line, width = expected(x[neighbours].values, w2[neighbours].values)
    pick = rng.choice(neighbours, trials)
    y, noise, middle = r[pick].values, rng.normal(size=(len(r), trials)), np.polyval(line, w2[pick].values)
    grid = np.r_[0, np.geomspace(0.001, 0.5, 50)]
    q = np.array([(np.log(np.nanstd(y + a * noise, axis=0, ddof=1)) - middle) / width for a in grid])
    rate = {level: np.maximum.accumulate((q > np.quantile(null, 1 - level)).mean(axis=1)) for level in (VARIES, BORDERLINE)}
    return pd.DataFrame(dict(added_scatter=grid, varies=rate[VARIES], varies_or_borderline=rate[BORDERLINE]))


def main(argv=None):
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    visits = pd.read_parquet(data("neowise_visits.parquet"))
    magnitudes = visits.drop_duplicates("object").set_index("object").w2mpro
    fields, null = {}, []
    for name, v in visits.groupby("star"):
        r, x, w2 = field(v, magnitudes)
        if r is None or len(x) - 1 < FEWEST:
            print(name, "not measurable: fewer than", FEWEST, "neighbours or too few visits")
            continue
        fields[name] = r, x, w2
        null += [dict(star=name, object=k, w2=w2[k], q=score(x, w2, k)) for k in x.index if k != 0]
    null = pd.DataFrame(null).sort_values("star").drop_duplicates("object")
    null.sort_values(["star", "object"] if "star" in null else "object").to_csv(results("variability_neighbours.csv"), index=False)
    rows, curves, middle = [], [], null.w2.median()
    for name, (r, x, w2) in fields.items():
        q = score(x, w2, 0)
        share = lambda t: (1 + (t.q >= q).sum()) / (1 + len(t))
        p = share(null)
        half = null[(null.w2 > middle) == (w2[0] > middle)]
        curve = sensitivity(r, w2, null.q.values, np.random.default_rng([seed(name), 3]))
        curves.append(curve.assign(star=name))
        d50, d95 = (float(np.interp(level, curve.varies, curve.added_scatter)) for level in (0.5, 0.95))
        others = np.exp(x.drop(0))
        rows.append(dict(star=name, w2=w2[0], visits=int(r[0].count()), neighbours=len(others), scatter=np.exp(x[0]), median_neighbour=others.median(),
                         ratio=np.exp(x[0]) / others.median(), rank=int((others >= np.exp(x[0])).sum()), q=q, p=p, p_same_brightness=share(half),
                         detectable_50=d50, detectable_95=d95, verdict="varies" if p < VARIES else "borderline" if p < BORDERLINE else "no variation detected"))
    table = pd.DataFrame(rows)
    table.to_csv(results("variability.csv"), index=False)
    pd.concat(curves).to_csv(results("variability_sensitivity.csv"), index=False)
    print(len(null), "neighbours; largest q:", np.sort(null.q)[::-1][:8].round(1))
    print(table.round(4).to_string(index=False))
    status = pd.read_csv(data("status/light.csv"))[["star", "visits", "w2_true_scatter", "p_varies"]].rename(columns=dict(visits="visits_status", p_varies="p_status"))
    both = table[["star", "visits", "ratio", "p"]].merge(status, on="star")
    both.to_csv(results("variability_check.csv"), index=False)
    print(f"{len(both)} stars with a value in light.csv; rank correlation of p {both.p.corr(both.p_status, method='spearman'):.3f}; called variable by both {((both.p < VARIES) & (both.p_status < VARIES)).sum()}, "
          f"here only {((both.p < VARIES) & ~(both.p_status < VARIES)).sum()}, in light.csv only {(~(both.p < VARIES) & (both.p_status < VARIES)).sum()}")


if __name__ == "__main__":
    main()
