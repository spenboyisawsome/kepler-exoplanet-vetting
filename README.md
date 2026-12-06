# Real Planet or Cosmic Impostor? Using Machine Learning to Vet Kepler Exoplanet Candidates

**Author:** Spencer J. · AI in Data Science Bootcamp, Fall 2026
**Figshare DOI:** https://doi.org/10.6084/m9.figshare.35233666
**Published files match GitHub commit:** [add commit hash]

## Research question

Using only the transit and host-star measurements in NASA's Kepler KOI table, how accurately can a machine-learning model tell confirmed planets apart from false positives, compared with a baseline that always guesses "false positive"?

**Hypothesis:** tree-based models will beat logistic regression, and planet radius and transit depth will be the strongest signs of a false positive.

## Project route

Statistics and EDA, plus the **machine-learning branch** (binary classification). Deep learning was not used: the data is a small table of numbers, so simpler models fit the question better.

## Dataset

- **Source:** NASA Exoplanet Archive, Kepler Objects of Interest Cumulative table
- **Accessed:** 2026-12-05 (snapshot saved as `data/kepler_koi_cumulative.csv`, 9,564 rows × 22 columns)
- **How to get it again:**
  ```
  curl -o data/kepler_koi_cumulative.csv "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepoi_name,kepler_name,koi_disposition,koi_pdisposition,koi_score,koi_period,koi_duration,koi_depth,koi_impact,koi_prad,koi_teq,koi_insol,koi_model_snr,koi_num_transits,koi_steff,koi_slogg,koi_srad,koi_kepmag,koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec+from+cumulative&format=csv"
  ```
  The notebook also downloads it automatically if the file is missing, for example in Google Colab. A new download can differ slightly from the 2026-12-05 snapshot.
- Full data dictionary, quality checks and cleaning log: [`DATA_DOCUMENTATION.md`](DATA_DOCUMENTATION.md)

## Tools

Python 3.13, pandas, NumPy, Matplotlib, seaborn, scikit-learn (see `requirements.txt`). Runs in Jupyter or Google Colab.

## How to run

**Notebook:** [`notebooks/Kepler_Planet_Vetting.ipynb`](notebooks/Kepler_Planet_Vetting.ipynb)

```
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace Kepler_Planet_Vetting.ipynb
```

In Google Colab: upload the notebook and choose Runtime → Run all. It downloads the data itself. Random seed: 42.

**Live demo** (used in the presentation):
```
python demo/vet_signal.py --tour                                   # a real planet, a false positive, an unconfirmed candidate
python demo/vet_signal.py K00752.01                                # any KOI by name
python demo/vet_signal.py --random                                 # a random unconfirmed candidate
python demo/vet_signal.py --manual prad=25 depth=40000 impact=1.2  # make up your own signal
```

## Key findings

- **Gradient boosting** (chosen by cross-validation F1) reached **F1 = 0.892, 92.0% accuracy and ROC AUC = 0.972** on held-out stars. The majority-class baseline gets 63.2% accuracy and logistic regression 80.2%.
- The most useful measurements were **planet radius, transit duration, signal-to-noise ratio and transit depth**.
- NASA's vetting flags alone give 98.8% accuracy because they helped decide the labels, so they were left out to avoid leakage.
- Of 1,977 unconfirmed candidates, **280** score at least 0.90. Two small, roughly Earth-temperature candidates stand out: K03034.01 and K05276.01.

## Limitations

- Confirmed planets are mostly strong, easy-to-confirm signals, so the model is less reliable on weak signals such as most candidates.
- Only catalog numbers were used, not light curves.
- The selected model fits its training data perfectly (F1 = 1.000 vs 0.908 in validation), so it partly memorizes, although its validation and test scores agree.

## Files

| Path | What it is |
|---|---|
| `PROJECT_IDEA.md` | Project proposal (class template) |
| `DATA_DOCUMENTATION.md` | Data source, dictionary, quality checks, cleaning, limitations (class template) |
| `notebooks/Kepler_Planet_Vetting.ipynb` | Full analysis, with outputs |
| `data/kepler_koi_cumulative.csv` | Raw data snapshot (unchanged) |
| `figures/` | Figures 1–10 used in the paper |
| `results/` | Model comparison, threshold table, cleaning log, feature importance, candidate scores, `summary.json` |
| `paper/` | Research paper (`paper.md` and `.docx`; export the PDF for Figshare) |
| `demo/vet_signal.py` | Command-line demo |
| `presentation/SPEAKER_SCRIPT.md` | What to say on each slide |

## References

- NASA Exoplanet Archive. (2026). *Kepler Objects of Interest, Cumulative table* [Data set]. https://exoplanetarchive.ipac.caltech.edu
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Full reference list in `paper/paper.md`.

## AI-use disclosure

I used Claude, an AI assistant, to write the code and draft the paper and slides. Claude also checked that the numbers in the paper and slides match the notebook output. I remain responsible for the work.
