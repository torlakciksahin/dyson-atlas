# Repeating the results

```
python -m dysonatlas.reproduce --quick          steps without long simulations, less than a minute
python -m dysonatlas.reproduce --processes 8    all steps
python -m dysonatlas.reproduce --compare        compare results/ with data/published again
```

Every step is a program of its own, `python -m dysonatlas.STEP`. It reads `data/` and, for some steps, results of earlier steps, writes CSV files to `results/` and prints a summary. `reproduce` runs the steps in the order below, keeps what they print in `results/log/`, and compares every number with `data/published`. If a step needs the result of an earlier step that you have not run, it uses the published one and says so. The environment variables `DYSON_ATLAS_DATA` and `DYSON_ATLAS_RESULTS` select other folders.

With other library versions the last digits of fits with simulated stars can change. The comparison allows relative differences of 1e-6; for the fits to J060604 it allows more, because some of their parameters depend on each other (`TOLERANCE` in `dysonatlas/reproduce.py`).

## Steps

| Step | What it does | Output |
|---|---|---|
| `classes` | Classifies seven stars whose SPHEREx spectrum a galaxy fits better than one blackbody, for the selection criterion on the spectrum | `classes.csv`, `classes_sets.csv`, `classes_galaxy_power.csv` |
| `status` | Applies the vetting rules to the 103 stars, 37 dusty stars and 50 control stars, and gives each its outcome with the reason | `status.csv`, `status_tests.csv`, `status_controls.csv`, `status_steps.csv`, `status_as_written.csv` |
| `pipelines` | Fits the unexplained sources again with the primary and the second pipeline and compares classes and 12 micron light with the longer runs in `data/status` | `primary_pipeline.csv`, `second_pipeline.csv`, `pipeline_check.csv` |
| `selection` | Applies the strict and the relaxed criteria to the 7950 fitted stars, varies the limits, and measures the completeness with simulated Dyson swarms | `strict_selection.csv`, `relaxed_selection.csv`, `relaxed_but_variable.csv`, `selection_steps.csv`, `selection_sensitivity.csv`, `completeness.csv`, `chance_upper_limits.csv` |
| `outcome` | Says where each of the 219 inspected stars ended. Stops with an error if a star has no outcome or two | `outcome.csv` |
| `variability` | Compares the scatter of the NEOWISE W2 fluxes of 71 stars with that of their neighbours | `variability.csv`, `variability_check.csv`, `variability_neighbours.csv`, `variability_sensitivity.csv` |
| `positions` | Share of the infrared sources that belong to their stars, from the offsets | `position_mixture.csv` |
| `periodic` | Periods of J060604, J212512 and J090214 | `periodic.csv` |
| `j060604` | Fits the models of J060604 to the same data (about two minutes with four processes) | `j060604_table8.csv`, `j060604.csv`, `j060604_parameters.csv` |
| `high_fraction` | Fits the stars with high fractional luminosities with material of up to 1000 K and of up to 1800 K | `high_fraction.csv` |
| `limits` | Upper limits on the occurrence of Dyson spheres in five samples | `limits/` |
| `catalogue` | One table of the 103 stars | `catalogue.csv` |
| `examined` | One table of all stars that were examined one by one | `examined_stars.csv` |
| `figures` | Figures of the paper | `figures/` |

## Outcome of the vetting

`status.csv` has the working name of the status and the class. In the paper they are:

| `status` | `infrared_class` | Paper |
|---|---|---|
| `unexplained` | `I` | single-temperature: one blackbody describes the excess |
| `unexplained` | `II` | multi-temperature: two blackbodies or a smooth distribution are needed |
| `ambiguous` | any | no natural origin is established, but a criterion is not met or was not measured |
| `natural origin` | any | a natural origin is measured by both pipelines |

The class `neither` means unclassified. The unexplained sources are divided by colour: with W1-W2 above 0.3 mag they are warm-excess sources, otherwise Dyson sphere candidates. The reddest candidate has 0.24 mag and the bluest warm-excess source 0.35 mag. `catalogue.csv` has the category directly.

- A value that was not measured is never read as zero or as passed. The column `not_measured` names it.
- A test counts as passed evidence (`powerful_tests_passed`) only if it would find its signature in this star with a probability of at least 0.8.
- "At least 3.5 sigma" at 12 micron means that none of 4000 simulations was as high.
- `chance_product` is N p_radio. `chance_product_corrected`, the value quoted in the paper, allows for the starlight at 12 micron, which pulls the measured position towards the star. `chance_product_high` is the 95 per cent upper limit that follows from the number of red sources counted, without this correction; a product of zero means that none was found. `starlight_factor` is the correction. `chance_product_95` in `catalogue.csv` includes it. The correction was written after the results were known and changes no status; it does decide whether the test for a chance alignment counts as passed evidence.
- 12 micron light more than 3 sigma above every sum of blackbodies in one of the four versions (two pipelines, two treatments of the WISE errors) makes a star ambiguous. The same holds for a galaxy or a line that only one pipeline finds.
- Six changes of the rules were made after the first results were known. `status_steps.csv` shows the effect of each, `status_as_written.csv` the outcome without them. The last two reduced the unexplained sources from 30 to 26: three have too much light at 12 micron in one version, and J131834 is ambiguous by individual judgement, because several signs of youth lie just below their limits.
- Findings that no program measures, such as cluster membership from the literature or optical fading with reddening, are rows of `data/status/judgements.csv` with their effect on the outcome.

`strict_selection.csv` lists the 78 stars before the limit on N p_radio (39 have `product` below 0.1), `relaxed_selection.csv` the 84 stars after it (203 before). Stars with an entry in `caution` show evidence of youth.

The criterion `spectrum` of the selection uses the flag `galaxy_or_hydrocarbons`, which was set when the SPHEREx spectra of the survey were measured: the spectrum shows the 3.3 micron band, or a galaxy fits better than one blackbody. A star with several temperatures should not fail because one blackbody is not enough. Such stars are compared again by `classes`, and pass if several temperatures describe the excess and no galaxy fits better.

## Models of J060604

### Table 9 of the paper

```
python -m dysonatlas.j060604 --table-9 --processes 4
```

This command repeats the fits of Table 9 and writes `results/j060604_table8.csv` (about one minute). The published copy is `data/published/j060604_table8.csv`.

| Column of Table 9 | Row `model` of the file | Infrared cycle: `infrared_minus_sinusoid` | Grey light: `chi2_grey_light` |
|---|---|---|---|
| Debris in step with a planet | `debris held by a planet, same period` | 24.04 | 5.66 |
| Debris completing two orbits per orbit of a planet | `debris held by a planet, 2:1 resonance` | 2.40 | 4.91 |
| Precessing dust ring around a close pair of stars | `precessing ring, rising faces` | -4.25 | 0.57 |
| Collectors on eccentric orbits | `eccentric orbits, steady cool component` | 2.91 | 1.01 |
| Collectors on circular orbits, facing the star | `star-facing collectors` | -3.00 | 0.67 |

Each model is fitted once to all values together: 1735 infrared values, 79 *Gaia* G transits, and the semi-amplitudes in BP, RP and at 1.6-2.4 micron. The infrared value is the part of chi-squared from the infrared data and the calibration, minus that of the sinusoid (1605.98). The grey light is the chi-squared of four semi-amplitudes: BP, RP, 1.6-2.4 micron, and G with 0.81 +- 0.08 per cent. `infrared_minus_sinusoid_with_scatter` gives the infrared value if W1 and W2 have an additional scatter of 6 per cent (6.18 for debris in step with a planet).

### All fits

`python -m dysonatlas.j060604 --processes 4` repeats these fits and then fits every model to the values in `data/j060604.csv` alone, which contain a random 228 of the 764 SPHEREx values at 3.0 to 3.8 micron. All models use the same program for the comparison and the same seven additional parameters: the level of the star in W1 and W2, the gains of three SPHEREx detectors, and the strength and phase of a modulation with a period of 50.1 d, which none of the models explains.

| Model | Description | Chosen before the fit |
|---|---|---|
| `sinusoid` | Warm area that varies as a sinusoid, steady cool area, reflected light of free strength. A reference without physics | - |
| `eccentric orbits` | Grey spheres on eccentric orbits, bunched in mean anomaly. The light is the same for large debris and for the elements of a Dyson swarm | - |
| `debris grains, bunch put in` | The same orbits with grains of silicate and carbon of many sizes | materials, slope of the size distribution |
| `debris held by a planet, same period` | The same grains, released by debris in step with a planet of 5 Jupiter masses. The bunch follows from its gravity. Steady cool area | the same, and mass and orbit of the planet |
| `debris held by a planet, 2:1 resonance` | As before; the planet needs two periods of the debris for one orbit | as before |
| `star-facing collectors` | Flat collectors on a circular orbit, bunched along it, with a free temperature. Steady cool area | - |
| `precessing ring, flat faces` | Dust ring almost perpendicular to the orbit of a close, eccentric pair of stars. Steady cool area | radius of the ring, eccentricity of the pair, tilt |
| `precessing ring, rising faces` | The same with faces that rise outwards | the same, and the slope of the faces |

- `chi2` counts all 1281 values, `chi2_infrared` the 1199 infrared ones with the limits on the calibration. SPHEREx values further than 4 sigma from the model count less than their square.
- `fitted` includes the parameter for the optical light. With these 1199 values, debris in step with a planet fits worse than the sinusoid by 14, and the other models that remain possible differ from it by at most 5.
- The ring with flat faces has the lowest `chi2`, but it is excluded: it would flicker as the stars cross its plane, and the *TESS* data contain at most 13 per cent of the predicted signal. This test is not part of `chi2`.
- `fitted` is the number of fitted parameters. It does not include the values in the last column, which were chosen by comparing many versions with the data, nor the three terms of the slow change in *G*, which are the same for all models. A model with chosen values had more freedom than `fitted` says.
- The fits start near the best version from wide searches, which are not repeated here. A fit from another start can end in another minimum. The debris in the 2:1 resonance has two different periods in one cycle, and only one of the two possible phases fits well.
- The orbits of the debris held by a planet were calculated separately. `data/j060604_held_debris.npz` holds the distances of the bodies and grains from the star that resulted.

## Tables of the paper

| Table | File in `data/published` or `results` |
|---|---|
| Selection criteria | limits in `dysonatlas/selection.py` (`LIMITS`), number of stars after each criterion in `selection_steps.csv` |
| Completeness for simulated Dyson swarms | `completeness.csv` |
| Diagnostics of the vetting and their results for dusty and control stars | `status_controls.csv`, rules in `dysonatlas/status.py`; the column 'Sensitive' counts the unexplained sources with `power` of at least 0.8 in `status_tests.csv` |
| Outcome of the vetting | `catalogue.csv`, `outcome.csv` |
| The 26 unexplained sources | `catalogue.csv`; the W2 scatter in per cent of the excess is 92.1 `w2_true_scatter` / `excess_share_w2` from `data/status/light.csv` |
| Stars with high fractional luminosities | `high_fraction.csv`: the ten stars with `kept` = True. `delta_chi2` compares the fits of up to 1000 K and of up to 1800 K; the paper keeps values below 4 |
| Eight candidates studied in detail | selected values from separate observations and searches; not repeated here |
| Occurrence limits | `limits/*.csv` |
| Periodic stars | `periodic.csv` has the periods from each light curve alone (J060604: 669 d from *WISE*, 664 d from *Gaia*). The adopted period of J060604, 670.8 d, comes from W1 and W2 together, that of J212512, 554 d, from *WISE* and SPHEREx together. These fits are not repeated here, nor are masses and temperatures |
| J060604 compared with earlier sources | from the literature |
| Explanations of J060604 (Table 9) | `j060604_table8.csv`: the rows 'Infrared cycle' and 'Grey light'. The other rows follow from the calculations described in the technical document |
| Priority targets | written by hand from the results above |

Tables of the technical document that follow from this repository:

| Table | File |
|---|---|
| Rejected stars with reasons | `data/rejected.csv` |
| Stars that miss only the limits on chance alignments and variability | `data/set_aside.csv` |
| Dusty comparison stars | `status.csv` (`group` = `dusty`) |
| Ambiguous sources and sources with a natural origin | `catalogue.csv` |
| Variation of the criteria | `selection_sensitivity.csv` |
| Changes of the rules | `status_steps.csv` |

## Figures

`python -m dysonatlas.figures NAME` draws one figure as PDF and PNG.

| Figure | Name | Drawn from |
|---|---|---|
| Single- and multi-temperature swarms | `swarms` | calculated in the program |
| Association of the excesses with the stars | `survey_tests` | plotted values in `data/figures/survey_*.csv`; the full survey is not included |
| Selection from the input catalogue to the outcome | `funnel` | results of `selection`, `status` and `outcome`; the numbers of the first five steps come from the catalogue searches |
| SEDs of the 26 unexplained sources | `gallery` | fits of the primary pipeline to `data/status`, repeated when the figure is drawn |
| Temperatures, fractional luminosities and velocities | `group` | plotted values in `data/figures/group_*.csv` |
| SEDs and images of five candidates | `five` | plotted values and image cut-outs in `data/figures/five_*` |
| Light curves of the periodic stars | `timeline` | averaged fluxes in `data/figures/timeline.csv`; the sinusoids are fitted in the program |
| Amplitude of J060604 against wavelength (technical document) | `greylight` | plotted values in `data/figures/greylight_*.csv` |
| J060604: SED, orbits, semi-amplitude at short wavelengths | `j060604` | plotted values in `data/figures/j060604_sed_*.csv` and `greylight_*.csv`; the bodies on their orbits are calculated in the program |
| Occurrence limits | `limits` | results of `limits` |
| Nearby stars and background galaxies (technical document) | `nearby` | plotted values in `data/figures/nearby_*.csv` |

The other figures of the technical document are not included.

## The galaxy rule on real stars

`python checks/galaxy_rule_on_real_stars.py 8 4 galaxy_rule.csv` adds blackbodies and real galaxies to the spectra of dwarfs without an excess and counts how often the rule of the vetting rejects the first and recognises the second. It is not part of `reproduce`.
