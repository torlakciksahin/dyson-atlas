"""Stars with high fractional luminosities: do they need material above 1000 K? (Table 7 of the paper)

Every star is fitted with a dwarf photosphere plus one or two blackbodies. The photosphere (colours of clean dwarfs within 100 pc,
data/photosphere_locus.csv) and the extinction, within its uncertainty, are free in each fit. The same fit is made twice, with
blackbodies of up to 1800 K and of up to 1000 K. `delta_chi2` is the difference. It is zero if the best fit has nothing above 1000 K.
A star is kept if it is below 4.

    python -m dysonatlas.high_fraction --processes 4

Output: high_fraction.csv. t1, t2, f and teff belong to the fit of up to 1000 K, the columns `_1800` to the other one. `f_low` and
`f_high` enclose all fits of up to 1000 K with chi-squared within 1 of the best one. f does not depend on the distance, except through the extinction.
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .bands import GRID, Bands
from .config import data, results

BANDS = ("bp", "g", "rp", "j", "h", "k", "w1", "w2", "w3", "w4")
COLUMNS = ["phot_bp_mean_mag", "phot_g_mean_mag", "phot_rp_mean_mag", "j_m_2mass", "h_m_2mass", "k_m_2mass", "w1mpro", "w2mpro", "w3mpro", "w4mpro"]
WISE = Bands()
ZERO_POINT = np.r_[3552.0, 3228.8, 2554.7, 1594.0, 1024.0, 666.8, [WISE.zero_point[b] / 1000 for b in BANDS[6:]]]  # Jy
WAVELENGTH = np.array([0.511, 0.622, 0.777, 1.235, 1.662, 2.159])  # micron, Gaia and 2MASS
EXTINCTION = np.array([1.08, 0.86, 0.63, 0.287, 0.182, 0.118, 0.059, 0.042, 0.06, 0.045])  # relative to V
MODEL_ERROR = np.array([0.04] * 6 + [0.045, 0.045, 0.06, 0.08])  # calibration, photosphere and variability
OPTICAL_ERROR = np.array([0.01, 0.005, 0.01, 0.03, 0.03, 0.03])  # mag
TEMPERATURES = np.r_[np.geomspace(100, 1000, 25), np.geomspace(1000, 1800, 8)[1:]].round(3)
LIMIT, HOTTEST, KEPT = 1000.0, 1800.0, 4.0


def planck(wavelength, temperature):
    """Planck function in Jy per steradian."""
    nu = 2.99792458e14 / wavelength
    return 2 * 6.62607e-27 * nu**3 / 2.99792458e10**2 / np.expm1(np.minimum(6.62607e-27 * nu / (1.380649e-16 * temperature), 600)) * 1e23


def blackbodies():
    """Flux densities of the blackbodies in the ten bands."""
    return np.array([np.r_[planck(WAVELENGTH, t), [WISE.flux(planck(GRID, t), b) for b in BANDS[6:]]] for t in TEMPERATURES])


def measurements(star):
    """Fluxes and errors in Jy. W4 below 2 sigma counts as a quarter of the quoted flux with an error of half of it."""
    flux = ZERO_POINT * 10 ** (-0.4 * star[COLUMNS].to_numpy(float))
    error = np.r_[OPTICAL_ERROR, star[["w1sigmpro", "w2sigmpro", "w3sigmpro", "w4sigmpro"]].to_numpy(float)]
    error = flux * np.hypot(0.921 * np.where(np.isfinite(error), error, 0.4), MODEL_ERROR)
    if not star.w4snr >= 2:
        flux[9], error[9] = flux[9] / 4, flux[9] / 2
    use = np.isfinite(flux) & np.array([b.upper() != star.left_out for b in BANDS])
    return flux, error, use


def solutions(flux, error, use, extinction, extinction_error):
    """chi-squared, f, both temperatures (0 if there is only one) and that of the star, for every photosphere, extinction and pair."""
    locus = pd.read_csv(data("photosphere_locus.csv"))
    photospheres, total = locus[[f"f_{b}" for b in BANDS]].to_numpy(), locus.bolometric.to_numpy()
    y = (flux / error)[use]
    body = (blackbodies() / error)[:, use]
    length = np.linalg.norm(body, axis=1)
    body = body / length[:, None]
    light = 5.6704e-5 * TEMPERATURES**4 / np.pi / length
    p, q = np.triu_indices(len(TEMPERATURES), 1)
    gram, by, yy = (body @ body.T)[p, q], body @ y, y @ y
    out = []
    for a in np.linspace(max(0, extinction - 2.5 * extinction_error), extinction + 2.5 * extinction_error, 11):
        penalty = ((a - extinction) / extinction_error) ** 2
        for i in range(len(locus)):
            z = (photospheres[i] * 10 ** (-0.4 * EXTINCTION * a) / error)[use]
            size = np.linalg.norm(z)
            z = z / size
            zy, zb = z @ y, body @ z
            g, h = 1 - zb**2, by - zb * zy  # blackbodies without their part along the photosphere
            one = h / g
            star = zy - zb * one
            ok = (one > 0) & (star > 0)
            chi2 = yy - star * zy - one * by + penalty
            f = one * light / np.where(ok, star, 1) * size / total[i]
            out.append(np.c_[chi2, f, TEMPERATURES, np.zeros(len(f)), np.full(len(f), locus.teff[i])][ok])
            g12 = gram - zb[p] * zb[q]
            d = g[p] * g[q] - g12**2
            u, v = (g[q] * h[p] - g12 * h[q]) / d, (g[p] * h[q] - g12 * h[p]) / d
            star = zy - zb[p] * u - zb[q] * v
            ok = (u > 0) & (v > 0) & (star > 0)
            chi2 = yy - star * zy - u * by[p] - v * by[q] + penalty
            f = (u * light[p] + v * light[q]) / np.where(ok, star, 1) * size / total[i]
            out.append(np.c_[chi2, f, TEMPERATURES[p], TEMPERATURES[q], np.full(len(f), locus.teff[i])][ok])
    return np.concatenate(out)


def bare(star):
    """chi-squared of the best photosphere without any blackbody."""
    flux, error, use = measurements(star)
    locus = pd.read_csv(data("photosphere_locus.csv"))
    y, best = (flux / error)[use], np.inf
    for a in np.linspace(max(0, star.a_v - 2.5 * star.a_v_error), star.a_v + 2.5 * star.a_v_error, 11):
        z = (locus[[f"f_{b}" for b in BANDS]].to_numpy() * 10 ** (-0.4 * EXTINCTION * a) / error)[:, use]
        best = min(best, (y @ y - (z @ y) ** 2 / (z**2).sum(1)).min() + ((a - star.a_v) / star.a_v_error) ** 2)
    return best


def fit(star):
    s = solutions(*measurements(star), star.a_v, star.a_v_error)
    cool = s[np.maximum(s[:, 2], s[:, 3]) <= LIMIT]
    free, best = s[np.argmin(s[:, 0])], cool[np.argmin(cool[:, 0])]
    near = cool[cool[:, 0] <= best[0] + 1, 1]
    return dict(star=star.star, source_id=star.source_id, distance_pc=round(1000 / star.parallax), teff=round(best[4]), t1=round(best[2]), t2=round(best[3]),
                f=round(best[1], 3), f_low=round(near.min(), 3), f_high=round(near.max(), 3), chi2=round(best[0], 2), chi2_1800=round(free[0], 2),
                delta_chi2=round(best[0] - free[0], 2), t1_1800=round(free[2]), t2_1800=round(free[3]), f_1800=round(free[1], 3),
                kept=bool(best[0] - free[0] < KEPT))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--processes", type=int, default=4)
    a = a.parse_args()
    stars = pd.read_csv(data("high_fraction_photometry.csv"), dtype={"source_id": str, "left_out": str}).fillna({"left_out": ""})
    with Pool(a.processes) as pool:
        table = pd.DataFrame(pool.map(fit, [r for _, r in stars.iterrows()], chunksize=1))
    table = table.sort_values(["kept", "f"], ascending=False)
    table.to_csv(results("high_fraction.csv"), index=False, lineterminator="\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
