# Data Documentation

## Dataset Name

Kepler Objects of Interest (KOI), Cumulative table

## Data Source

- **Organization / Website:** NASA Exoplanet Archive, operated by Caltech/IPAC for NASA (https://exoplanetarchive.ipac.caltech.edu)
- **Dataset URL:** https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepoi_name,kepler_name,koi_disposition,koi_pdisposition,koi_score,koi_period,koi_duration,koi_depth,koi_impact,koi_prad,koi_teq,koi_insol,koi_model_snr,koi_num_transits,koi_steff,koi_slogg,koi_srad,koi_kepmag,koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec+from+cumulative&format=csv
- **Date Accessed:** 2026-12-05 (saved as `data/kepler_koi_cumulative.csv`)
- **Collection method:** Kepler space telescope photometry (2009–2013), processed by the Kepler team's pipeline; dispositions come from NASA vetting and follow-up observations.
- **Usage terms:** NASA Exoplanet Archive data is publicly available. I cite the archive as the data source (see References).

## Why I Chose This Dataset

It is official NASA data, it is large enough to train and test a model (7,587 signals with a settled label), and it has a clear yes/no target: confirmed planet or false positive. The class's sample exoplanet project also uses the NASA Exoplanet Archive, which showed me it was a good fit for a course project.

## Dataset Overview

| Item | Description |
|---|---|
| Number of rows | 9,564 |
| Number of columns | 22 |
| File format | CSV |
| Target variable | `koi_disposition` (CONFIRMED vs FALSE POSITIVE) |
| Main feature types | Numerical (plus text identifiers and 0/1 flags) |

## What Does One Row Represent?

One row is one **Kepler Object of Interest (KOI)**: a repeating dip in the brightness of one star that Kepler flagged as a possible planet. A star can have several KOIs. For example, `K00752.01` and `K00752.02` are two signals around the same star (number 752).

## Important Variables

| Variable | Meaning | Type | Unit | Example | Role |
|---|---|---|---|---|---|
| `kepoi_name` | KOI identifier; the part before the dot is the host star | Text | – | K00752.01 | Identifier; used to group by star |
| `kepler_name` | Official planet name, if confirmed | Text | – | Kepler-227 b | Metadata (not used) |
| `koi_disposition` | NASA's final label | Categorical | – | CONFIRMED | **Target** |
| `koi_pdisposition` | Kepler pipeline's own label | Categorical | – | CANDIDATE | Excluded (leakage) |
| `koi_score` | Kepler's disposition confidence score | Numerical | 0–1 | 1.0 | Excluded (leakage); used only to compare at the end |
| `koi_period` | Orbital period | Numerical | days | 9.49 | Predictor |
| `koi_duration` | How long the transit lasts | Numerical | hours | 2.96 | Predictor |
| `koi_depth` | How much the star dims | Numerical | parts per million (ppm) | 615.8 | Predictor |
| `koi_impact` | Impact parameter: 0 = crosses the star's centre, above 1 = grazing | Numerical | unitless | 0.146 | Predictor |
| `koi_prad` | Planet radius implied by the transit | Numerical | Earth radii | 2.26 | Predictor |
| `koi_teq` | Equilibrium temperature of the planet | Numerical | Kelvin | 793 | Predictor |
| `koi_insol` | Starlight received, compared with Earth | Numerical | Earth flux | 93.59 | Predictor |
| `koi_model_snr` | Signal-to-noise ratio of the transit fit | Numerical | unitless | 35.8 | Predictor |
| `koi_num_transits` | Number of transits observed | Numerical | count | 142 | Predictor |
| `koi_steff` | Star's surface temperature | Numerical | Kelvin | 5455 | Predictor |
| `koi_slogg` | Star's surface gravity | Numerical | log10(cm/s²) | 4.467 | Predictor |
| `koi_srad` | Star's radius | Numerical | Sun radii | 0.927 | Predictor |
| `koi_kepmag` | Star brightness in the Kepler band (bigger = fainter) | Numerical | magnitude | 15.347 | Predictor |
| `koi_fpflag_nt`, `_ss`, `_co`, `_ec` | Kepler vetting flags: not transit-like, stellar eclipse, centroid offset, ephemeris match | 0/1 | – | 0 | Excluded (leakage); tested separately |

## Target Variable

- **Target Variable:** `koi_disposition`
- **What does it represent?** Whether NASA has confirmed the signal as a planet or ruled it out.
- **Possible target values:**
  - CONFIRMED (2,748 rows) → 1, the positive class
  - FALSE POSITIVE (4,839 rows) → 0
  - CANDIDATE (1,977 rows) → not used for training; scored by the final model

## Data Quality

### Missing Values

- [x] Yes
- [ ] No
- [ ] I have not checked yet

363 KOIs (3.8%) have no fitted transit or star values (depth, impact, radius, temperature, signal-to-noise, star properties). `koi_num_transits` is missing for 1,142 rows (11.9%) and `koi_insol` for 321 rows (3.4%). `kepler_name` is blank for 71% of rows, which is expected because only confirmed planets get a name.

### Duplicate Rows

- [ ] Yes
- [x] No
- [ ] I have not checked yet

There are 0 exact duplicate rows and 0 repeated KOI names. Many stars have more than one KOI, but those are different signals, not duplicates.

### Unusual or Incorrect Values

- 1 KOI has a transit depth of 0 ppm, which is impossible for a real dip. I treat it as missing.
- 1,644 KOIs have an inferred radius above 30 Earth radii, and some are in the thousands. These are kept: they are real catalogue values, and a "planet" bigger than any planet is one of the clearest signs of a false positive.
- 1,308 KOIs have an impact parameter above 1 (grazing). These are valid and kept.
- Period, depth and radius span several orders of magnitude, so I use log scales.

**Notes:** No row was deleted to improve a model score.

## Data Cleaning

| Cleaning Step | What I Did | Why |
|---|---|---|
| Missing values | Filled with the median, inside the model pipeline (fit on training data only) | Missingness is limited, and dropping rows would lose data |
| Duplicate records | Checked; none found | – |
| Data types | All measurement columns are already numeric | – |
| Category names | Kept the three disposition labels as-is; mapped CONFIRMED to 1 and FALSE POSITIVE to 0 | Needed for binary classification |
| Outliers | Kept, and used log scales for skewed columns | They are valid values and carry information |
| Leakage | Removed `koi_score`, `koi_pdisposition` and the four `koi_fpflag_*` columns from the model inputs | They were used to decide the labels |
| Unsettled labels | Held the 1,977 CANDIDATE rows out of training | Their true answer is unknown |

The full log with counts is saved as `results/cleaning_log.csv`.

## Feature Preparation

**Changes Made:**
1. Took log10 of nine heavy-tailed columns (period, duration, depth, radius, temperature, insolation, signal-to-noise, number of transits, star radius).
2. Added `log_depth_ratio`: the depth expected from the planet and star sizes divided by the observed depth. It should be close to 1 for a real planet.
3. Added `log_snr_per_transit`: signal-to-noise divided by the square root of the number of transits.

## Train/Test Split

- **Training Data (%):** 80% (6,066 KOIs), with 5-fold group cross-validation inside it for choosing the model
- **Testing Data (%):** 20% (1,521 KOIs)
- **Random Seed:** 42
- **Split method:** grouped by host star (`GroupShuffleSplit`), so no star appears in both sets.

## Possible Data Limitations

1. **Label bias.** "Confirmed" planets are the ones that were easiest to confirm (bright stars, strong signals, short orbits). The model may be less reliable on weak signals, like most of the unconfirmed candidates.
2. **Summary numbers only.** The table holds fitted values, not the raw light curves, so the model cannot see the shape of each dip or check whether the light moves between pixels.
3. **One mission, one snapshot.** Results describe Kepler targets as of 2026-12-05. Labels can change as follow-up continues, and the model may not carry over to other telescopes without retraining.

## Responsible Use of the Data

- Does the dataset contain personal information? No
- Could the dataset contain bias? Yes

**Responsible-use notes:**
The data describes stars and planets, not people, so there are no privacy concerns. The main bias is in which signals got confirmed, and I discuss it in the paper. The model's probabilities should be used to rank signals for follow-up, not to declare a signal a planet or a false positive.

## Data Files in This Project

| File | Purpose |
|---|---|
| `data/kepler_koi_cumulative.csv` | Original dataset, unchanged |
| `notebooks/Kepler_Planet_Vetting.ipynb` | Cleaning, exploration, modelling and evaluation |
| `results/cleaning_log.csv` | Cleaning decisions and counts |
| `results/candidate_scores.csv` | Model scores for the 1,977 unconfirmed candidates |

## Reproducibility

Code used to prepare the data is located in: `notebooks/Kepler_Planet_Vetting.ipynb` (sections 2–4). If the CSV is missing, for example in Google Colab, the notebook downloads it again from the NASA Exoplanet Archive.

## References

1. NASA Exoplanet Archive. (2026). *Kepler Objects of Interest, Cumulative table* [Data set]. NASA Exoplanet Science Institute, Caltech/IPAC. Retrieved December 5, 2026, from https://exoplanetarchive.ipac.caltech.edu
2. Chen, D. (2026). *Exoplanet discovery methods* [Sample final project]. AI in Data Science Bootcamp. https://github.com/duochen/data-science-bootcamp/tree/main/FinalProjectExamples/astronomy/exoplanet-discovery-methods
