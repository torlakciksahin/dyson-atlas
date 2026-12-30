# Data

Measurements behind the paper, and in `published/` the results that follow from them. `docs/reproduce.md` describes the programs. `SHA256SUMS` lists a checksum for every file; `python -m dysonatlas.archive` compares them.

Conventions:

- `source_id` is the Gaia DR4 number. `star` is a short key: `J......` is the start of the coordinate name, and E0 to E30 and F01 to F50 are comparison and control stars. `names.csv` translates the names S1 to S22 of earlier versions.
- Fluxes are in mJy, angles in arcsec, temperatures in K, distances in pc, times in MJD, unless the column name says otherwise. Magnitudes are in the system of each catalogue.
- An empty field means "not measured", never "zero" and never "passed".
- `sigma_c` in texts and `spreads` in column names is the robust standard deviation of control stars of similar colour and brightness.
- `first` and `second` in column names refer to the primary and the second pipeline, `_enlarged` to WISE errors that include the scatter seen by NEOWISE.

| Folder or file | Contents |
|---|---|
| `names.csv` | names S1 to S22 of earlier versions, with the short name used now and the *Gaia* number |
| `published/` | results quoted in the paper; `catalogue.csv` is the best starting point |
| `tested_stars.parquet`, `selection.parquet`, `rejected.csv`, ... | [selection](#selection) |
| `status/` | [vetting](#vetting-status) of the 103 stars, with comparison and control stars |
| `periodic_stars*` | [light curves of the periodic stars](#periodic-stars) |
| `j060604*` | [data for the models of J060604](#models-of-j060604) |
| `high_fraction_photometry.csv` | photometry of the 13 stars with high fractional luminosities, with the extinction A_V and its uncertainty. `left_out`: band that is not used, because *Gaia* G of J205426 disagrees with BP and RP |
| `set_aside.csv` | 43 stars without an identified natural origin that miss only the limit on chance alignments, and four that also miss the limit on variability. `indication`: `none` or `weak` signs of a natural origin; fractional luminosity `f` as a fraction |
| `periodic_list.csv` | names, positions, distances and periods of the three stars with periodic infrared excesses |
| `photosphere_locus.csv` | flux densities (Jy) of clean dwarfs within 100 pc for BP-RP from 0.45 to 3.24, for 1594 Jy in J, with temperature and bolometric flux (erg/s/cm2) |
| `limits/` | samples for the [occurrence limits](#occurrence-limits-limits) |
| `figures/` | [plotted values](#figures-figures) of figures that cannot be drawn from the other tables |

## Selection

| File | Contents |
|---|---|
| `tested_stars.parquet` | The 26,064 stars to which the first cuts were applied, with Gaia DR4, 2MASS and AllWISE photometry. `mixture_chi2`: chi-squared of the best sum of blackbodies, empty for 431 stars without a fit; `mixture_chi2_first_test`: the value used for the first cut, before a correction of the WISE magnitude conversion. `fitted` marks 7943 stars that were fitted. Seven more rows of `selection.parquet` come from 753 stars that had been fitted before |
| `selection.parquet` | The 7950 fitted stars with every value that the strict and the relaxed selection use (columns below) |
| `rejected.csv` | The 116 stars rejected when they were inspected individually. `step`: B not a dwarf (52), C natural origin (39), D no source at the star (7), E chance alignment not excluded (6), F dust or ice feature in the infrared spectrum (12) |
| `spectrum_criterion.csv` | 20 stars that the criterion on the SPHEREx spectrum concerns. `reason`: `band`, the 3.3 micron band or a similar one is present; `galaxy`, a galaxy fits better than one blackbody. The seven stars of the second kind have a key `star` and are classified by `dysonatlas.classes` |
| `spectrum_criterion_visits.parquet`, `spectrum_criterion_photometry.parquet` | SPHEREx fluxes and photometry of these seven stars |
| `galaxy_fields.parquet` | AllWISE sources in 14 comparison fields, used to count unrelated red sources. `fragment` marks parts of one nearby galaxy |
| `artificial_swarms.parquet` | 3000 simulated Dyson swarms added to real stars. `f_true`, `T_true` and `several_temperatures` describe the swarm, `star` is the host, the other columns are what the search measures. `position_sigma`: offset in units of its error; `galaxies_within_position`: unrelated galaxies expected within the position limit |
| `reference_stars.parquet`, `spherex_reference.parquet` | Photometry and SPHEREx spectra of the dwarfs that serve as photosphere templates |
| `galaxy_spectra.parquet` | 138 galaxy templates at redshifts from 0 to 3 in the SPHEREx bins (`f0` to `f42`, centres at 1.1 exp[0.035 (i + 0.5)] micron), the WISE bands (`f43` to `f46`) and at 10.7 micron (`f47`), relative to 12 micron. `red_light`: flux in the Gaia RP band on the same scale |
| `wise_response/` | Relative response curves of the WISE bands (WISE project) |
| `neowise_visits.parquet` | Half-yearly NEOWISE means of 36 vetted and 35 dusty stars and up to 50 neighbours of each (`is_neighbour`). `half_year` is twice the year, rounded; `w2mpro` is the AllWISE magnitude |
| `control_stars.csv`, `control_visits.parquet` | 1097 dwarfs without an excess in 21 fields around sources of the paper (`near`: the source), with SPHEREx fluxes; used by `checks/`. For three fields the source is not in the vetting sample and `near` is empty |

### Columns of `selection.parquet`

| Column | Meaning |
|---|---|
| `Ts`, `Av`, `f`, `T`, `rms` | Temperature of the star, extinction in V (mag), infrared fraction, temperature of the blackbody, scatter of the fit in the WISE bands (mag) |
| `ln_f_error`, `ln_T_error` | Errors of ln f and ln T |
| `extinction_limited` | The star was fitted again because the first fit had used more extinction than the whole column of Galactic dust |
| `w3_excess_sigma` | Excess at 12 micron in units of its error |
| `second_component_gain`, `second_component_sigma` | Gain in chi-squared through a second blackbody, and significance of the excess at 4.6 micron |
| `mixture_chi2`, `mixture_rms` | Chi-squared and scatter of the best mixture of blackbodies between 60 and 1500 K |
| `k_w2_sigma`, `w1_w2_sigma` | How far K-W2 and W1-W2 lie from normal dwarfs, in sigma |
| `position_offset`, `position_error`, `position_u95` | Position of the 12 micron source on the images: distance from the star, error, 95 per cent upper limit |
| `point_source_at_star`, `artefact_flag` | Result of the checks on place, shape and blending, and AllWISE warning at 12 micron |
| `images_seen`, `image_note` | Whether the images were inspected individually, and what was found |
| `excess_w3mag`, `excess_w2w3_low`, `excess_w3w4` | Magnitude and colours of the excess alone |
| `field_count`, `local_count` | Unrelated sources expected within 0.5 arcsec of any star of the survey, from the comparison fields and from the surroundings of the star. `local_count` is empty where it was not measured |
| `count_from`, `radio_from` | Which measurement gave `local_count` and `p_radio`. Empty: not measured |
| `p_radio`, `radio_sigma` | Share of comparable galaxies that are as faint in the radio as the star, and strongest radio detection in sigma |
| `galaxy_or_hydrocarbons` | A galaxy fits the SPHEREx spectrum better than one blackbody, or the 3.3 micron band is present (see docs/reproduce.md) |
| `w1_scatter`, `w2_scatter`, `fade_w1`, `fade_w2` | Scatter of the half-yearly means and fading since 2010 (mag) |
| `cause_note` | Known natural origin, from catalogues, the literature or our tests |
| `caution` | Signs of youth. They do not count as a criterion; the paper gives the numbers of stars with and without them. |

## Vetting (`status/`)

`python -m dysonatlas.status` derives the outcome from these tables and nothing else. To add a star, add its rows; what is missing is reported as not measured, and a star without a class or a value for the chance alignment is ambiguous.

| File | Contents |
|---|---|
| `stars.csv` | `group` = `star`: the 103 vetted stars; `dusty`: 35 known dusty stars; `control`: 50 dwarfs without an excess. Two vetted stars are known dusty stars too (`also_dusty_control`). `measured`: `main` for 80 vetted stars measured together, `added` for 23 measured later in the same way. `teff`, `A0`: temperature and extinction used; `teff_colour`, `A0_colour`: values that reproduce the observed colour. `equal_pair`: two stars of equal light. `name` is the coordinate name, for a control star the short name of the vetted source near it |
| `spherex_visits.parquet`, `photometry.parquet` | SPHEREx fluxes, one row for each visit, and Gaia, 2MASS and AllWISE photometry of all these stars. For J201043, W1 and W2 are NEOWISE means, because the AllWISE values are affected by a diffraction spike |
| `comparison_stars.parquet`, `comparison_visits.parquet`, `hot_star_colours.parquet` | Photosphere templates of the vetting: 76 stars with SPHEREx spectra and 2328 hot stars with WISE colours |
| `class_sets.csv` | Primary pipeline: one blackbody, two blackbodies, a smooth distribution of temperatures and galaxies, for five template sets (`n_reference`). `mode`: `map` is the decisive run with 20,000 simulations; `low` and `high` use 0.7 and 1.3 times the extinction, `pairA` and `pairT` the extinction or temperature from the colour, `wide` the enlarged errors. `gain`, `p`: gain in chi-squared from a second temperature, and the share of simulated one-temperature swarms with at least this gain. `w3_surplus`: 12 micron flux above the best model in units of its error |
| `class_second.csv` | The same in the second pipeline. `p_free`: any sum of blackbodies |
| `surplus12.csv` | Light at 12 micron above every sum of blackbodies in both pipelines. `first_p`: share of 4000 simulations that are as high. `w1_scatter`, `w2_scatter`: scatter of the NEOWISE magnitudes |
| `galaxy_second.csv` | Galaxies against the model of the class in the second pipeline, for stars near the limit |
| `lines.csv`, `bands.csv` | Infrared lines and ices; hydrocarbon and diamond bands at 3.29 and 3.53 micron. `without_best`, `without_highest`: significance without the strongest visit. `control_limit`: limit from control stars |
| `h_alpha.csv` | H alpha in the Gaia catalogue (negative is emission) and in the Gaia prism spectrum (positive is emission), and the calcium triplet |
| `weak_signs.csv`, `control_signs.csv` | H alpha, gas lines and the 3.29 micron band of each star, and of control stars, for the test that adds up weak signs |
| `radius.csv` | Radius in units of a dwarf of the same temperature, from J and K. `excess_share_*`: infrared light taken off; `distance_error`: relative error of the parallax |
| `free_mixture.csv` | Does any sum of blackbodies describe the star? |
| `groups.csv` | Search for a young group around the star: co-moving stars found (`together`) and expected, membership, number and height of low-mass stars above the main sequence. `power`: share of artificial groups that the test finds |
| `chance.csv` | Offset of the 12 micron source, unrelated red sources expected within 0.5 arcsec, radio factor. `product_low`, `product_high`: 95 per cent range of the product. `product_wider_count`: product if red sources are counted over a wider area. `_first`: values before missing counts were completed |
| `light.csv` | Variability in W2 (`p_varies`: share of neighbouring stars that scatter at least as much for their brightness; the paper counts a star as variable if this is below 0.01. `published/variability.csv` repeats the test with other neighbours; there J050547, J192338 and J052821 also fall just below 0.01, from 0.010 to 0.012 here) and Gaia G, and orbits known from Gaia |
| `temperatures.csv` | Temperatures and fractional luminosities with 68 per cent ranges, for one and for two blackbodies |
| `test_power.csv` | Probability that each test finds its signature in this star |
| `visir.csv` | Photometry near 10.7 micron from VISIR, published or from the ESO archive |
| `judgements.csv` | Findings that no program measures. `effect`: `origin`, `ambiguous`, `size` (not a dwarf) or `remark` (no effect); `effect_as_written`: the same under the rules as first written; `last_step`: counted only since the last change of the rules |
| `extinction_second.csv` | Extinction law of the second pipeline (Gordon et al. 2023, R_V = 3.1) relative to V |
| `preliminary_list.csv` | 24 stars that met the criteria before the vetting with one method, for `status_steps.csv` |

## Periodic stars

| File | Contents |
|---|---|
| `periodic_stars.csv` | Mean W1 and W2 fluxes for each WISE visit (mJy) of J060604, J212512 and J090214; for J060604 also the Gaia G transits (relative flux) and the SPHEREx flux at 4.4 to 5.0 micron averaged over 2 d (mJy) |
| `periodic_stars_optical.csv` | Relative change of the optical flux: J060604 in DECam and SkyMapper (nightly means), J212512 in Gaia G and ZTF |
| `periodic_stars_spherex.parquet` | SPHEREx fluxes of the three stars, one row for each visit |

## Models of J060604

| File | Contents |
|---|---|
| `j060604.csv` | The 1281 values to which the models are fitted: 23 visits in W1 and in W2, W3, W4, 1151 SPHEREx fluxes beyond 3 micron, 79 *Gaia* *G* transits, and the semi-amplitudes of the 670.8-d variation in BP, RP and at 1.6 to 2.4 micron (columns below) |
| `j060604_detector4.csv` | The other 536 SPHEREx fluxes at 3.0 to 3.8 micron, in the same columns. `j060604.csv` has a random 228 of the 764 usable ones, because the images were first drawn at random to save time |
| `j060604_grains.npz` | Grains of silicate, of amorphous carbon and of a mixture, calculated with Mie theory: `absorption_*` and `scattering_*` [radius, wavelength] are efficiencies, scattering without the light that goes nearly straight on (angles below 30 degrees), and `temperature_*` [radius, distance] is the temperature (K) near this star |
| `j060604_held_debris.npz` | Distances of debris held by a planet, for a planet with the same period and for one with twice the period (`two_to_one`). `*_bodies` [eccentricity, phase, distance]: share of the bodies at each distance, times 65535. `*_grains` [radius, life, eccentricity, phase, distance]: the same for the grains that they release. `*_number`: bodies followed at each eccentricity. `life` is in orbits of the debris; `phase` has 24 steps in 670.8 d |

| Column of `j060604.csv` | Meaning |
|---|---|
| `source` | Band or instrument |
| `detector` | SPHEREx detector |
| `mjd`, `wavelength_um` | Time and wavelength |
| `quantity` | What `value` and `error` are: `flux_mjy`, `relative_flux` (*Gaia*), or `relative_semi_amplitude` (share of the star) |

The star is already subtracted from W3 (0.050 mJy) and W4 (0.017 mJy). The errors are those of the measurements; the program adds 2 per cent of the flux in W1 and W2, 3 per cent for SPHEREx and 0.0033 for *Gaia*. These fluxes are a separate reduction for the models: W1 and W2 differ from `periodic_stars.csv` by up to 4 per cent, and SPHEREx from `periodic_stars_spherex.parquet` by 4 per cent (rms). The *Gaia* transits are the same.

## Occurrence limits (`limits/`)

| File | Contents |
|---|---|
| `near_sample.parquet`, `far_sample.parquet` | One star in 128, drawn at random before any infrared selection: stars of any type within 300 pc at \|b\| ≥ 20°, and main-sequence stars at 300 to 1500 pc and \|b\| > 20° |
| `near_excesses*.parquet`, `far_excesses.parquet` | Stars with an excess that fits a swarm. `ratio`: infrared light divided by visible light |
| `near_chance_galaxies.parquet` | Number of galaxies expected by chance |
| `artificial_sources.parquet` | Recovered positions of artificial sources added to the WISE images |
| `known_age_stars.parquet`, `known_age_open_sources.csv` | Stars known to be old, and those with an infrared source that remains unexplained. `wrong_2mass_star`: the K magnitude belongs to another star |
| `old_dwarfs_searched.csv`, `other_searches.csv`, `star_colours.csv` | Sizes of the other searches, and mean colours of dwarfs |

`flux_1e13_w_m2` is the flux of the star in 10⁻¹³ W m⁻². `fits_150K_0.1`: the excess is compatible with a swarm of 150 K and a ratio of at least 0.1. `position_problem`: why a position was not used. `open_at_0.1`, `doubtful_at_0.1`: the source is unexplained, or doubtful, for swarms with a ratio of at least 0.1. `log_bolometric`: 2.5 log₁₀ of the bolometric flux (W m⁻²) of a star with G = 0.

## Figures (`figures/`)

| File | Contents |
|---|---|
| `survey_offsets.csv` | Number of excess sources in intervals of the offset from the star |
| `survey_motion.csv` | Proper motion of the WISE source along the stellar motion, relative to that of the star, against the share of the excess in W1 and W2 |
| `survey_rates.csv` | Dwarfs with a centred excess per million stars in intervals of tangential velocity (km/s): most probable value and percentiles |
| `nearby_*.csv` | Observed numbers of nearby stars with an excess, and those predicted for background galaxies |
| `group_*.csv` | Temperatures, fractional luminosities and velocities of the unexplained sources, emission-line stars and dusty stars, from the survey fit with one blackbody; velocities of emission-line stars; distribution for matched field stars |
| `five_*` | Model curves, photometry and image cut-outs of five candidates. The optical images are from Pan-STARRS, that of J101654 from the Dark Energy Camera, and the 12 and 22 micron images from unWISE. The images are stored on the scale on which they are shown |
| `timeline.csv` | Averaged light curves of the periodic stars |
| `j060604_sed_points.csv`, `j060604_sed_curves.csv` | Photometry of J060604, and its star, warm and cool blackbody in 2010 March; `warm_minimum` and `warm_maximum` within the cycle (all in erg/s/cm2) |
| `greylight_*.csv` | Semi-amplitude of J060604 against wavelength, and the models; `held_debris`: carbon grains of debris held by a planet |

## Origin

Catalogue values are from Gaia DR4, 2MASS, AllWISE, NEOWISE, LoTSS, RACS and NVSS. SPHEREx fluxes are our photometry on the public SPHEREx images, and offsets of the 12 micron sources our measurements on stacked WISE images. Gaia light curves are the DR4 epoch photometry; DECam, SkyMapper and ZTF light curves are relative to neighbouring stars. The galaxy templates are 129 observed spectra of Brown et al. (2014) and nine templates of Salvato et al. (2009), redshifted and averaged over the bands; please cite these papers if you use them. The extinction law was calculated with the package `dust_extinction`. All other tables are results of this work.
