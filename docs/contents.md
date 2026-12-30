# Contents

| I want to ... | Go to |
|---|---|
| see all 274 stars that were examined one by one, with outcome and reason | [`data/published/examined_stars.csv`](../data/published/examined_stars.csv) |
| look up a star, or fit your own | `python -m dysonatlas.star`, [see the front page](../README.md#use) |
| see the 103 stars with category, temperatures, *f* and reason | [`data/published/catalogue.csv`](../data/published/catalogue.csv) |
| know why a star has its category | `status.csv` in `data/published`, rules in `dysonatlas/status.py` |
| know why a star of the survey was rejected | [`data/rejected.csv`](../data/rejected.csv) |
| use the SPHEREx spectra and photometry of the stars | `data/status/spherex_visits.parquet`, `data/status/photometry.parquet` |
| use the light curves of J060604, J212512 and J090214 | `data/periodic_stars*` |
| compare models of J060604 with the data, or test your own | `dysonatlas/j060604/`, data in `data/j060604.csv`, results in `data/published/j060604_table8.csv` (Table 9 of the paper) and `j060604.csv` |
| see the stars with high fractional luminosities | `data/published/high_fraction.csv` (Table 7 of the paper), program `dysonatlas/high_fraction.py` |
| use the photometry of all 26,064 tested stars | `data/tested_stars.parquet` |
| find the file behind a table or figure of the paper | [`docs/reproduce.md`](reproduce.md) |
| find a star by a name of an earlier version (S1 to S22) | [`data/names.csv`](../data/names.csv) |
| look up a file or column | [`data/README.md`](../data/README.md) |
| read about the methods in detail | [`docs/technical_document.pdf`](technical_document.pdf) |

All tables are CSV or Parquet; `pandas.read_csv` and `pandas.read_parquet` open them.

## What is included and what is not

Included are the fitted parameters and test results of all 7950 stars, all measurements of the 103 vetted stars, the 37 dusty comparison stars and the 50 control stars, the simulated swarms, the samples behind the occurrence limits, the light curves of the three periodic stars, and the physical models of J060604: a swarm or debris on eccentric orbits, grains of silicate and carbon, debris held by a planet, collectors that face the star, and a precessing dust ring. All of them are fitted to the same 1281 values with the same program.

Not included are

- the programs that searched the Gaia and WISE catalogues and measured the WISE and SPHEREx images. They need the complete public catalogues and images of these surveys. The technical document describes them, and their results are the input tables here;
- the searches of other samples (completely covered stars, white dwarfs), of which only the numbers enter the limits;
- the wide searches that gave the starts of the J060604 fits and the shape of the ring, and the orbit calculations behind the debris held by a planet, whose result is stored as a table.

Stars can be added without changing a program: add their rows to the tables in `data/status` and run `python -m dysonatlas.status`.

## Structure

```
dysonatlas/           programs, one module for each step
dysonatlas/figures/   one module for each figure
dysonatlas/j060604/   models of J060604
data/                 measurements, described in data/README.md
data/published/       results as quoted in the paper
docs/                 steps, tables and figures; technical document
tests/                tests, run with pytest
checks/               a longer test of the galaxy rule on real stars
```
