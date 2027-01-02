<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo.svg" width="460" alt="dyson atlas">
  </picture>
</p>

<p align="center">A search for partial Dyson spheres among 48 million stars</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-257de0" alt="Code: MIT license"></a>
  <a href="LICENSE-DATA"><img src="https://img.shields.io/badge/data-CC%20BY%204.0-257de0" alt="Data: CC BY 4.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-257de0" alt="Python 3.10 or later">
</p>

A Dyson sphere would absorb starlight and give it off again as infrared waste heat. Dyson Atlas looks for that heat around stars from *Gaia* DR4 with *WISE*, 2MASS and SPHEREx. This repository holds the candidates, the measurements and the code of the first paper.

**Contact:** `torlakciksahin@gmail.com`

<p align="center"><img src="docs/j060604.png" width="760" alt="Infrared excess of J060604 from 2010 to 2026 with a period of 671 days"></p>

<p align="center"><sub>J060604.54−583447.4, an old star whose infrared excess has varied threefold every 671 days for 16 years. It remains unexplained.</sub></p>

## Results

| | |
|---|---:|
| Stars searched | **48.4 million** |
| Stars examined one by one | [274](data/published/examined_stars.csv) |
| Vetted with two independent pipelines | [103](data/published/catalogue.csv) |
| Dyson sphere candidates | **18** |
| Warm-excess sources | 8 |
| Stars with high fractional luminosities, 0.08 to 0.41 | [10](data/published/high_fraction.csv) |
| Stars with periodic infrared excesses | [3](data/periodic_list.csv) |

A candidate is a star whose infrared excess has no natural origin that we could identify. It is not a detection.

## Install

```bash
git clone https://github.com/torlakciksahin/dyson-atlas
pip install -e ./dyson-atlas
```

## Use

Run these in the repository folder.

```bash
python -m dysonatlas.star J201043              # look up a star
python -m dysonatlas.star --fit my_stars.csv   # fit your own stars
python -m dysonatlas.reproduce --quick         # check the main numbers of the paper
python -m dysonatlas.reproduce                 # repeat all results and figures
```

The look-up takes a name or a *Gaia* DR4 number and knows all 26,064 tested stars.

## Acknowledgements

Dyson Atlas was supported by a research grant from [Emergent Ventures](https://www.mercatus.org/emergent-ventures).

## Citation

Please cite the paper, *Dyson Atlas I. A search for partial Dyson spheres among 48 million Gaia DR4 stars* (S. Torlakcik, in preparation), and the surveys behind the data. [`CITATION.cff`](CITATION.cff) has the reference.

[Contents](docs/contents.md) · [Reproduce the paper](docs/reproduce.md) · [Technical document](docs/technical_document.pdf) · [Data](data/README.md) · Code under the [MIT license](LICENSE), data and documents under [CC BY 4.0](LICENSE-DATA)
