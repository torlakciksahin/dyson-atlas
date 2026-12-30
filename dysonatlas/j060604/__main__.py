"""Fit every model of J060604 again, each from a start near its best version.

    python -m dysonatlas.j060604 --processes 4                 all fits
    python -m dysonatlas.j060604 --table-9 --processes 4       only those of Table 9 of the paper

For Table 9, every model is fitted to 1735 infrared values, 79 Gaia G transits, and the semi-amplitudes in BP, RP and at 1.6 to 2.4 micron.
Output: j060604_table8.csv. The column `infrared_minus_sinusoid` is the row 'Infrared cycle' of the table and `chi2_grey_light` the row
'Grey light'. `infrared_minus_sinusoid_with_scatter` is the same difference if W1 and W2 have an additional scatter of 6 per cent.

The other fits use only a random 228 of the 764 SPHEREx values at 3.0 to 3.8 micron, which leaves 1199 infrared values. Output: j060604.csv
(chi-squared of all values and of the infrared ones with the calibration, number of fitted parameters, semi-amplitudes) and
j060604_parameters.csv (the fitted parameters; the functions of each model explain them).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from ..config import results
from .fits import MODELS, MORE, one


def table_8(pool):
    fits = [pd.DataFrame([row for row, _ in pool.map(one, MORE, [True] * len(MORE), [scatter] * len(MORE))]) for scatter in (0.0, 0.06)]
    plain, scattered = [(f.chi2_infrared - f.chi2_infrared[f.model == "sinusoid"].item()).round(2) for f in fits]
    return fits[0].assign(infrared_minus_sinusoid=plain, infrared_minus_sinusoid_with_scatter=scattered)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--processes", type=int, default=4)
    a.add_argument("--table-9", "--table-8", dest="table_8", action="store_true", help="only the fits of Table 9 of the paper")
    a = a.parse_args(argv)
    with ProcessPoolExecutor(a.processes) as pool:
        table = table_8(pool)
        table.to_csv(results("j060604_table8.csv"), index=False)
        print(table.to_string(index=False))
        if a.table_8:
            return
        rows, parameters = zip(*pool.map(one, MODELS))
    table = pd.DataFrame(rows)
    table.to_csv(results("j060604.csv"), index=False)
    pd.DataFrame([dict(model=m, parameter=k, value=float(f"{v:.5g}")) for m, p in zip(MODELS, parameters) for k, v in p.items()]).to_csv(results("j060604_parameters.csv"), index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
