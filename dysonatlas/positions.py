"""How many of the infrared sources of the unexplained stars belong to their stars?

The measured offsets are described by a mixture. A source that belongs to its star is displaced only by the measurement error. An unrelated
source falls anywhere within the radius to which the selection accepts sources, with equal chance per unit area. The program gives the
best share of sources that belong to their stars and its lower limit (95 per cent, equal prior weight for all shares).

The selection accepts a source only within 3 sigma of the star. The limit on N p_radio, where N grows with the square of the 95 per cent limit on
the offset, narrows this further, so the radius differs from star to star. The result for fixed radii is given for comparison; it
overstates how much the positions can show.

    python -m dysonatlas.positions
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import ncx2

from .config import results
from .outcome import listed
from .selection import LIMITS, MATCH_RADIUS

RADII = (0.6, 1.0)  # arcsec


def upper_limit(distance, error):
    """95 per cent limit on the true distance of a source."""
    return error * np.sqrt(ncx2.ppf(0.95, 2, (distance / error) ** 2))


def accepted_radius(error, product, limit_95):
    """Largest distance at which the selection would have kept a candidate."""
    three = 3 * error
    if product >= LIMITS["product"]:
        raise ValueError("the product of a candidate must be below the limit")
    # N grows with the square of limit_95 up to 1 arcsec
    allowed = min(limit_95, 2 * MATCH_RADIUS) * np.sqrt(LIMITS["product"] / product) if product > 0 else np.inf
    if allowed >= 2 * MATCH_RADIUS or upper_limit(three, error) <= allowed:
        return three
    return brentq(lambda d: upper_limit(d, error) - allowed, 1e-6, three)


def share_on_star(distance, error, radius):
    """Best share and 95 per cent lower limit. `radius` is one number or one for each star."""
    distance, error, radius = np.asarray(distance, float), np.asarray(error, float), np.asarray(radius, float)
    own = distance / error**2 * np.exp(-0.5 * (distance / error) ** 2) / (1 - np.exp(-0.5 * (radius / error) ** 2))
    unrelated = 2 * distance / radius**2
    share = np.linspace(0, 1, 2001)
    likelihood = np.log(share[:, None] * own + (1 - share[:, None]) * unrelated).sum(1)
    weight = np.exp(likelihood - likelihood.max())
    return share[likelihood.argmax()], np.interp(0.05, np.cumsum(weight) / weight.sum(), share)


def main():
    kept = listed("unexplained")
    print("without a measured position:", " ".join(kept.star[kept.position_offset.isna()]) or "none")
    kept = kept[kept.position_offset.notna()]
    table = pd.DataFrame(dict(star=kept.star, group=kept.infrared_class, distance=kept.position_offset, error=kept.position_error))
    table["radius"] = [accepted_radius(e, p, u) for e, p, u in zip(table.error, kept.chance_product, kept.position_u95)]
    rows = []
    for label, part in (("both classes", table), ("class I", table[table.group == "I"]), ("class II", table[table.group == "II"])):
        for name, radius in (("as accepted", part.radius), *((f"{r} arcsec", r) for r in RADII)):
            best, limit = share_on_star(part.distance, part.error, radius)
            rows.append(dict(stars=label, number=len(part), radius=name, best_share=best, lower_limit_95=limit))
    rows = pd.DataFrame(rows)
    rows.to_csv(results("position_mixture.csv"), index=False)
    print(rows.to_string(index=False))
    print("accepted radii:", table.set_index("star").radius.round(2).to_dict())


if __name__ == "__main__":
    main()
