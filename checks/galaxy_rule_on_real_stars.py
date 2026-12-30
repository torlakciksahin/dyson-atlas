"""The galaxy rule on real stars. Not part of `reproduce`.

data/control_stars.csv lists dwarfs without an excess near 21 of the sources, with public SPHEREx spectra measured in the same way. Each gets
  (a) the blackbody of the source near it (dysonatlas.galaxies must not call it a galaxy), and
  (b) a real galaxy of the same 12 micron flux and of similar colour (which it should recognise).
The SPHEREx spectra and the W1 and W2 fluxes are real; W3 and W4 are those of the model with random errors as large as those of the source, at least 4 per cent.

    python checks/galaxy_rule_on_real_stars.py STARS_PER_FIELD PROCESSES OUTPUT.csv

`simple` is a rule that only asks for a gain in chi-squared above 9, `calibrated` the rule of the paper, with 1000 simulated swarms for each template set.
Three fields lie near stars that are not in the vetting sample and are left out.
"""
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from dysonatlas import galaxies as G
from dysonatlas.bands import Bands
from dysonatlas.config import data
from dysonatlas.fitting import CENTRES, MAX_P, MIN_FAILED, MIN_GAIN, WISE, Reference, Star

N = len(CENTRES)
shared = {}


def prepare():
    bands, galaxies = Bands(), pd.read_parquet(data("galaxy_spectra.parquet"))
    stars, own = pd.read_csv(data("control_stars.csv")), pd.read_csv(data("status/stars.csv")).query("group == 'star'").set_index("star")
    light = pd.read_parquet(data("status/photometry.parquet")).set_index("source_id")
    light["teff"] = own.set_index("source_id").teff
    visits = pd.concat([pd.read_parquet(data("control_visits.parquet")), pd.read_parquet(data("status/spherex_visits.parquet"), filters=[("source_id", "in", list(own.source_id))])])
    shared.update(bands=bands, reference=Reference(bands), stars=stars, own=own.source_id, photometry=light, visits=dict(tuple(visits.astype({"flux_mjy": float}).groupby("source_id"))),
                  table=galaxies, spectra=galaxies[[f"f{i}" for i in range(N + 5)]].values)


@lru_cache(None)
def source_star(source):
    return Star(shared["visits"][source], shared["photometry"].loc[source], shared["reference"], shared["bands"])


def with_excess(visits, field, source, excess):
    """The visits and the photometry of a control star after an excess, given for a star of unit brightness, has been added."""
    zero, own = shared["bands"].zero_point, shared["photometry"].loc[source]
    row = own.copy()
    row["k"] = field.k
    for b in ("w1", "w2"):
        row[b + "mpro"], row[b + "sigmpro"] = field[b + "mpro"], field[b + "sigmpro"]
    bare = Star(visits, row, shared["reference"], shared["bands"]).sets[10]
    excess = excess * bare["scale"]
    visits = visits.assign(flux_mjy=visits.flux_mjy + np.interp(visits.wavelength_um, CENTRES, excess[:N]))
    rng = np.random.default_rng(int(field.source_id) % 2**32)
    for j, b in enumerate(WISE):
        if b in ("w1", "w2"):
            flux = zero[b] * 10 ** (-0.4 * field[b + "mpro"]) + excess[N + j]
        else:
            flux = (bare["broad"][j] * bare["scale"] + excess[N + j]) * (1 + rng.normal() * np.hypot(own[b + "sigmpro"] / 1.0857, 0.04))
        row[b + "mpro"] = -2.5 * np.log10(flux / zero[b])
    return visits, row


def rule(name, visits, row, faint):
    """The rule for one star with an excess, for the spectra of those galaxies that would not show in red light."""
    star, models = Star(visits, row, shared["reference"], shared["bands"]), {}
    for n, s in star.sets.items():
        y = np.nan_to_num(s["y"])
        r = s["fit"](y)
        i = max(r["t1"][0], 0)
        models[n] = r["coef1"][0][0], r["coef1"][0][2] * star.bodies[i], lambda y, fit=s["fit"]: fit(y)["chi1"], star.finer(n, y, i)[3]
    rows = G.judge(name, star, models, shared["spectra"][faint], shared["table"].name.values[faint], shared["table"].z.values[faint], power=False, repeat=0)[0]
    gain, p = (np.array([r[c] for r in rows]) for c in ("galaxy_gain", "galaxy_p"))
    return dict(simple=(gain > MIN_GAIN).sum() >= MIN_FAILED, calibrated=((gain > MIN_GAIN) & (p < MAX_P)).sum() >= MIN_FAILED, gain=np.median(gain), p=np.median(p))


def one(index):
    field = shared["stars"].iloc[index]
    source, visits, name = shared["own"][field.near], shared["visits"][field.source_id], f"{field.near} {field.source_id}"
    row, s = shared["photometry"].loc[source], source_star(source)
    x = s.sets[10]
    r = x["fit"](np.nan_to_num(x["y"]))
    t, part = max(int(r["t1"][0]), 0), np.random.default_rng([zlib.crc32(name.encode()), 5]).integers(20)  # a temperature between the steps of the fit
    body = r["coef1"][0, 2] / x["scale"] * s.bodies[t, G.W3] * s.between[part, t] / s.between[part, t, G.W3]
    faint = G.faint_enough(shared["table"], body[G.W3] * x["scale"], row.rp) & np.isfinite(shared["spectra"]).all(1)
    pick = np.flatnonzero(faint)[G.real_galaxies(body, shared["spectra"][faint], shared["table"].name.values[faint], np.random.default_rng(zlib.crc32(name.encode())))[0][0]]
    galaxy = shared["spectra"][pick] * body[G.W3] / shared["spectra"][pick, G.W3]
    out = dict(near=field.near, source_id=field.source_id, galaxy=shared["table"].name[pick], z=shared["table"].z[pick])
    for kind, excess in (("swarm", body), ("galaxy", galaxy)):
        out |= {f"{kind}_{k}": v for k, v in rule(f"{name} {kind}", *with_excess(visits, field, source, excess), faint).items()}
    return out


if __name__ == "__main__":
    each, processes, output = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    index = pd.read_csv(data("control_stars.csv")).dropna(subset=["near"]).groupby("near").sample(each, random_state=1).index
    with ProcessPoolExecutor(processes, initializer=prepare) as pool:
        table = pd.DataFrame(pool.map(one, index))
    table.to_csv(output, index=False)
    for c, text in (("swarm_simple", "blackbodies rejected, simple rule"), ("swarm_calibrated", "blackbodies rejected, calibrated rule"), ("galaxy_simple", "galaxies recognised, simple rule"), ("galaxy_calibrated", "galaxies recognised, calibrated rule")):
        share = table[c].mean()
        print(f"{text}: {table[c].sum()} of {len(table)} = {share:.3f} +- {(share * (1 - share) / len(table)) ** 0.5:.3f}")
