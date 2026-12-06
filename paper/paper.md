# Real Planet or Cosmic Impostor? Using Machine Learning to Vet Kepler Exoplanet Candidates

**Author:** Spencer J.
AI in Data Science Bootcamp, Fall 2026
**DOI:** https://doi.org/10.6084/m9.figshare.35233666

## Abstract

NASA's Kepler mission flagged about 9,500 repeating dips in starlight as possible planets, but many of these signals were later shown to be false positives caused by eclipsing binary stars, background stars or instrument noise. This project asks how accurately a machine-learning model can separate confirmed planets from false positives using only the transit and host-star measurements in the NASA Exoplanet Archive's Kepler KOI table. After cleaning and feature engineering, 7,587 labeled signals were split 80/20 by host star, and six classifiers were compared using 5-fold group cross-validation, with F1 for the planet class as the main metric. Gradient boosting had the best validation F1 (0.908). On the held-out test set it reached an F1 of 0.892, 92.0% accuracy and a ROC AUC of 0.972, compared with 63.2% accuracy for a majority-class baseline and 80.2% for logistic regression. Planet radius, transit duration, signal-to-noise ratio and transit depth were the most useful measurements. Including NASA's own vetting flags raised accuracy to 99.7%, but those flags were used to make the labels, so they were left out. Applied to 1,977 unconfirmed candidates, the model rated 280 as strong planet candidates. Because those candidates are much weaker signals than the training data, low scores for the rest should be read with caution.

## 1. Introduction

Most known exoplanets were found with the transit method. When a planet passes in front of its star, the star gets slightly dimmer for a few hours, and the dip repeats every orbit. The size of the dip depends on how big the planet is compared with the star. An Earth-sized planet in front of a Sun-like star blocks only about 0.008% of the light.

From 2009 to 2013, NASA's Kepler space telescope watched about 150,000 stars and flagged thousands of these repeating dips as Kepler Objects of Interest (KOIs) (Borucki et al., 2010). A dip does not prove that a planet is there. Two stars eclipsing each other, a faint eclipsing pair behind the target star, or noise from the spacecraft can all produce a similar signal. Confirming each KOI needs extra observations, which take time and telescope access. A model that ranks signals by how planet-like they look could help decide which ones to follow up first.

**Primary research question:** Using only the transit and host-star measurements in NASA's Kepler KOI table, how accurately can a machine-learning model tell confirmed planets apart from false positives, compared with a baseline that always guesses "false positive"?

**Hypothesis:** Tree-based models (decision tree, random forest, gradient boosting) will beat logistic regression, and planet radius and transit depth will be the strongest signs of a false positive, because eclipsing binary stars are bigger than planets and block more light.

## 2. Background / Related Work

The Kepler team built an automated vetting system called the Robovetter, which used a set of rules and diagnostic tests to sort KOIs into planet candidates and false positives for the final Kepler catalog (Thompson et al., 2018). Those diagnostics appear in the archive as the four `koi_fpflag` columns. Shallue and Vanderburg (2018) trained a neural network on Kepler light curves, the full brightness measurements over time, to identify planets. This project is simpler. It uses only the summary numbers in the KOI table and course-level models, so the results show how much can be learned from the catalog alone.

The confirmed planets also show known population patterns. Fulton et al. (2017) found a gap in the sizes of small planets at about 1.5 to 2 Earth radii, called the radius valley. Seeing this pattern in the cleaned data is a useful check that the data was handled correctly.

The bootcamp's sample project on exoplanet discovery methods (Chen, 2026) uses the same NASA Exoplanet Archive and points out that the known planets reflect selection effects, meaning which planets are easiest to detect. This project applies that idea to confirmation: confirmed planets are also the ones that were easiest to confirm.

## 3. Dataset

The data is the Kepler Objects of Interest Cumulative table from the NASA Exoplanet Archive (NASA Exoplanet Archive, 2026), downloaded through the archive's TAP API on December 5, 2026. One row is one KOI, a repeating dip in one star's brightness. The download has 9,564 rows and 22 columns. Table 1 shows how the rows are labeled.

**Table 1. KOIs by NASA disposition**

| Disposition | Rows | Use in this project |
|---|---|---|
| CONFIRMED | 2,748 | Positive class (1) |
| FALSE POSITIVE | 4,839 | Negative class (0) |
| CANDIDATE | 1,977 | Not used for training; scored at the end |

![Figure 1. Kepler Objects of Interest by disposition.](../figures/fig1_dispositions.png)

The model uses 13 measurements: orbital period (days), transit duration (hours), transit depth (parts per million), impact parameter, planet radius (Earth radii), equilibrium temperature (K), insolation (relative to Earth), signal-to-noise ratio, number of transits, and the star's temperature (K), surface gravity, radius (Sun radii) and Kepler magnitude. A full data dictionary with units and roles is in `DATA_DOCUMENTATION.md`.

Six columns were excluded to avoid **leakage**: `koi_score`, `koi_pdisposition` and the four `koi_fpflag` vetting flags. These come from the vetting process that decided each label, so a model trained on them would be copying NASA's answers instead of learning from the measurements.

**Data quality.** There were no duplicate rows or repeated KOI names. 363 KOIs (3.8%) have no fitted transit or star values, the number of transits is missing for 11.9% of rows, and one KOI has an impossible transit depth of 0 ppm. Large values were kept: 1,644 KOIs have an inferred radius above 30 Earth radii, which is bigger than any planet, but these are real catalog values and one of the clearest signs of a false positive.

## 4. Methodology

**Cleaning.** Missing values were filled with the median of each column. This was done inside the model pipeline, so the medians were learned from training data only. The depth of 0 ppm was treated as missing. No rows were deleted to improve a score. The cleaning decisions and counts are saved in `results/cleaning_log.csv`.

**Features.** Nine heavily skewed columns were converted to log10 scale, because values like orbital period range from under 1 day to over 1,000 days. Two new features were added:
- **Depth ratio:** the depth expected from the planet and star sizes divided by the observed depth. For a real planet this should be close to 1.
- **Signal-to-noise per transit:** the signal-to-noise ratio divided by the square root of the number of transits.

This gave 15 input features.

**Exploration.** Histograms compared the two classes on each feature (Figure 2). A period-radius plot and a radius histogram described the confirmed planets (Figures 3 and 4). A Spearman correlation heatmap checked which features move together (Figure 5).

**Split.** Many stars have more than one KOI, and the part of the KOI name before the dot identifies the star. If two KOIs from the same star ended up in both training and testing, the model could recognize the star instead of learning about planets. The data was therefore split 80/20 **by host star** using `GroupShuffleSplit` (random seed 42). That gave 6,066 KOIs for training and 1,521 for testing (559 planets and 962 false positives), with no star in both sets.

**Models.** Six scikit-learn models (Pedregosa et al., 2011) were compared: a majority-class baseline, logistic regression, k-nearest neighbors (k = 15), a decision tree (maximum depth 8), a random forest (400 trees) and gradient boosting (400 rounds, learning rate 0.05). Each model was scored with 5-fold group cross-validation on the training set.

**Metrics and model selection.** The main metric, chosen before comparing models, was **F1 for the planet class**. Only 37% of the labeled KOIs are planets, so accuracy alone can be misleading. The model with the best cross-validation F1 was selected. The test set was used only once, to evaluate the models after that choice. Accuracy, precision, recall, ROC AUC and confusion matrices are also reported.

**Threshold and explainability.** Out-of-fold cross-validation predictions on the training set were used to see how the decision threshold changes the two types of mistake. Permutation importance on the test set and logistic regression coefficients were used to see which measurements each model relies on.

**Leakage check.** As a separate test, the selected model was retrained with only the vetting flags, and with the flags plus the physical features, to measure how much of the answer those flags contain.

## 5. Results

### 5.1 Exploration

Figure 2 compares the two classes. Many false positives have inferred radii of about 20 to 100 Earth radii and dips of 1% to 100% of the star's light, which matches eclipsing stars rather than planets. False positives are also more common at very short periods, around 1 day, and a group of them appears near 370 days, close to the length of Kepler's own orbit around the Sun. Impact parameters above 1, meaning the object only grazes the edge of the star, occur almost only among false positives.

![Figure 2. Feature distributions for confirmed planets and false positives.](../figures/fig2_feature_distributions.png)

Most confirmed planets are between 1 and 4 Earth radii, a size with no example in our Solar System (Figures 3 and 4). There are fewer planets near 1.5 to 2 Earth radii, which matches the radius valley described by Fulton et al. (2017).

![Figure 3. Period-radius diagram of the 2,748 confirmed Kepler planets.](../figures/fig3_period_radius.png)

![Figure 4. Radius distribution of confirmed planets, with the radius valley shaded.](../figures/fig4_radius_hist.png)

Several features are strongly correlated with each other (Figure 5). For example, depth goes with radius, and temperature goes with insolation. This matters later when reading the logistic regression coefficients.

![Figure 5. Spearman correlations between the engineered features and the label.](../figures/fig5_correlation.png)

### 5.2 Model comparison

**Table 2. Model comparison (main metric: F1 for the planet class)**

| Model | Training F1 | Validation (CV) F1 | Test F1 | Test accuracy | Test precision | Test recall | Test ROC AUC | Strengths and weaknesses |
|---|---|---|---|---|---|---|---|---|
| Baseline (majority) | 0.000 | 0.000 | 0.000 | 0.632 | 0.000 | 0.000 | 0.500 | The score to beat |
| Logistic Regression | 0.742 | 0.740 | 0.731 | 0.802 | 0.730 | 0.733 | 0.876 | Simple and explainable; misses non-linear patterns |
| K-Nearest Neighbors | 0.885 | 0.867 | 0.860 | 0.890 | 0.810 | 0.916 | 0.958 | No training step; depends on scaling |
| Decision Tree | 0.913 | 0.861 | 0.846 | 0.882 | 0.816 | 0.878 | 0.923 | Easy to read as rules; overfits easily |
| Random Forest | 0.990 | 0.895 | 0.880 | 0.911 | 0.877 | 0.882 | 0.967 | Strong and stable; harder to explain |
| **Gradient Boosting** | **1.000** | **0.908** | **0.892** | **0.920** | **0.881** | **0.903** | **0.972** | Best validation score; least transparent |

Gradient boosting had the best validation F1 and was selected. On the test set it reached an F1 of 0.892 and 92.0% accuracy, 28.8 percentage points above the baseline and 11.8 points above logistic regression (Table 2, Figure 6). Validation and test scores agree to within about 1.5 points for every model, and the standard deviation of cross-validation accuracy for gradient boosting was 0.008.

![Figure 6. Test accuracy, F1 and ROC AUC for each model.](../figures/fig6_model_comparison.png)

On the 1,521 test KOIs, gradient boosting made 122 mistakes: 68 false positives labeled as planets and 54 real planets missed. Logistic regression made 301 mistakes (152 and 149) (Figure 7).

![Figure 7. Confusion matrices for logistic regression and gradient boosting, and ROC curves for all models.](../figures/fig7_confusion_roc.png)

### 5.3 Threshold

**Table 3. Effect of the decision threshold for gradient boosting (out-of-fold predictions on the training set)**

| Threshold | Precision | Recall | F1 | Missed planets (FN) | False alarms (FP) |
|---|---|---|---|---|---|
| 0.3 | 0.876 | 0.943 | 0.908 | 124 | 293 |
| 0.4 | 0.886 | 0.930 | 0.908 | 153 | 261 |
| 0.5 | 0.900 | 0.915 | 0.908 | 185 | 223 |
| 0.6 | 0.908 | 0.899 | 0.903 | 222 | 199 |
| 0.7 | 0.921 | 0.876 | 0.898 | 271 | 164 |

F1 stays at 0.908 between thresholds of 0.3 and 0.5, so the default of 0.5 was kept (Table 3). The threshold still changes which mistakes happen. Lowering it to 0.3 keeps 61 more real planets at the cost of 70 more false alarms.

### 5.4 What the models rely on

![Figure 8. Permutation feature importance for the gradient-boosting model.](../figures/fig8_feature_importance.png)

For gradient boosting, the most important features were planet radius, transit duration, signal-to-noise ratio, transit depth and orbital period (Figure 8). Shuffling the radius column lowered test ROC AUC by 0.062, the largest drop of any feature. The depth ratio feature ranked ninth, probably because radius and depth already carry most of the same information.

![Figure 10. Logistic regression coefficients.](../figures/fig10_logreg_coefficients.png)

Logistic regression agrees on the direction of the main effects: a larger radius (coefficient −2.58) and a deeper transit (−2.39) push the prediction toward false positive (Figure 10). Some coefficients, such as the large positive value for signal-to-noise ratio (+4.91), are hard to read on their own, because that feature is strongly correlated with depth and radius.

### 5.5 Leakage check

**Table 4. Gradient boosting with and without NASA's vetting flags (test set)**

| Inputs | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| Physical features only (final model) | 0.920 | 0.892 | 0.972 |
| Vetting flags only | 0.988 | 0.983 | 0.991 |
| Physical features + vetting flags | 0.997 | 0.996 | 1.000 |

The four vetting flags alone give 98.8% accuracy, and adding them to the physical features gives 99.7% (Table 4). This confirms that the flags carry almost the whole answer and would have made the model look much better than it really is.

### 5.6 Unconfirmed candidates

The final model was retrained on all 7,587 labeled KOIs and used to score the 1,977 candidates (Table 5, Figure 9).

**Table 5. Predicted planet probability for the unconfirmed candidates**

| Model P(planet) | Candidates |
|---|---|
| 0.90 or higher | 280 |
| 0.50 to 0.90 | 277 |
| 0.10 to 0.50 | 364 |
| Below 0.10 | 1,056 |

![Figure 9. Predicted planet probability for unconfirmed candidates, and comparison with NASA's koi_score.](../figures/fig9_candidates.png)

The model's probabilities agree only weakly with NASA's own disposition score (Spearman correlation 0.31). The candidates are much weaker signals than the training data. Their median signal-to-noise ratio is 11.0, compared with 28.6 for confirmed planets and 34.3 for false positives.

Of 88 candidates that are small (0.5 to 2 Earth radii) and receive about as much starlight as Earth (0.25 to 2 times), two score above 0.5: K03034.01 (1.66 Earth radii, 31-day orbit, about 291 K, P = 0.995) and K05276.01 (2.0 Earth radii, 221-day orbit, about 235 K, P = 0.67). The full lists are in `results/candidate_scores.csv` and `results/temperate_small_candidates.csv`.

## 6. Discussion

The results mostly support the hypothesis. All three tree-based models beat logistic regression on validation F1, which suggests that the boundary between planets and false positives is not linear. For example, a very large radius points to a false positive at any period, while a small radius is suspicious mainly when the transit is grazing. Planet radius was the most important feature, as expected. Transit depth ranked fourth for gradient boosting, behind duration and signal-to-noise ratio, so that part of the hypothesis is only partly supported.

The important features match what an astronomer would check. Objects larger than about 2 Jupiter radii are almost certainly stars. A transit's duration is limited by the size of the star and the orbit, so a dip that lasts the wrong amount of time is suspicious. Very deep, very strong signals are typical of two stars eclipsing. This is an association, not proof of cause. The model learned which measurements tend to go with each label, not why a signal is false.

Gradient boosting scored a perfect 1.000 F1 on its own training data but 0.908 in cross-validation, so it partly memorizes the training set. It was still kept, because its validation and test scores were the best of all six models and stayed close together, which shows that it still works on stars it has not seen. Random forest shows the same pattern (0.990 on training data and 0.895 in validation), and it is a reasonable alternative that the course covers directly.

The leakage check shows why it matters to know where each column comes from. A 99.7% model would look impressive, but it would only be repeating NASA's vetting decisions. The 92.0% result shows what the physical measurements alone can do.

The low scores for many candidates were the most unexpected result. A likely explanation is that the model has seen very few weak signals of either kind, so it is unsure about faint candidates. This is a selection effect: signals that were easy to confirm are over-represented among the confirmed planets. It fits the point made in the class sample project (Chen, 2026) that the known planet population reflects what is easiest to detect.

## 7. Limitations

- **Label bias.** Confirmed planets are mostly bright, strong, short-period signals, so the model is less reliable on weak signals. This is why its low scores for many candidates should not be read as "definitely not a planet".
- **Summary numbers only.** The model never sees the light curves, so it cannot use the shape of each dip, secondary eclipses or shifts in the star's position, which professional vetting tools use. This likely explains much of the gap between 92% and the 98.8% reached by the vetting flags.
- **Correlated features.** Several inputs move together, so logistic regression coefficients and permutation importance can understate or misassign the effect of a group of related features.
- **Overfitting.** The selected model fits its training data perfectly. Validation and test results are stable, but more tuning, such as fewer boosting rounds or shallower trees, was not explored.
- **One snapshot.** The labels are from December 5, 2026, and some may change as follow-up continues. The model was trained only on Kepler data, so it may not work on other telescopes without retraining.

## 8. Future Work

- Weight training examples by signal-to-noise ratio, or test only on signals with signal-to-noise similar to the candidates, to see how much the label bias affects the scores.
- Add features from the Kepler light curves to close part of the gap with the vetting flags.
- Try a small, planned tuning of gradient boosting and random forest using validation data to reduce overfitting.
- Test the approach on data from NASA's TESS mission, Kepler's successor.

## 9. Conclusion

This project asked how well a machine-learning model can separate confirmed Kepler planets from false positives using only the transit and host-star measurements. Gradient boosting, selected by cross-validation F1, reached an F1 of 0.892 and 92.0% accuracy on stars it had never seen, well above the 63.2% baseline and the 80.2% of logistic regression. The most useful measurements were planet radius, transit duration, signal-to-noise ratio and depth, which match how astronomers recognize false positives. Within this dataset, catalog measurements alone are enough to rank Kepler signals usefully, but the model should be used to prioritize follow-up rather than to confirm planets, especially for weak signals.

## AI-Use Disclosure

I used Claude, an AI assistant, to write the code and draft the paper and slides. Claude also checked that the numbers in the paper and slides match the notebook output. I remain responsible for the work.

## Data and Code Availability

The data is publicly available from the NASA Exoplanet Archive. The exact download query and a saved copy of the December 5, 2026 snapshot are in the project repository: https://github.com/spenboyisawsome/kepler-exoplanet-vetting. The notebook `notebooks/Kepler_Planet_Vetting.ipynb` reproduces every figure and table in this paper. The paper and reproducibility files are published on Figshare: https://doi.org/10.6084/m9.figshare.35233666.

## References

Borucki, W. J., Koch, D., Basri, G., Batalha, N., Brown, T., Caldwell, D., et al. (2010). Kepler planet-detection mission: Introduction and first results. *Science, 327*(5968), 977–980.

Chen, D. (2026). *Exoplanet discovery methods* [Sample final project]. AI in Data Science Bootcamp. https://github.com/duochen/data-science-bootcamp/tree/main/FinalProjectExamples/astronomy/exoplanet-discovery-methods

Fulton, B. J., Petigura, E. A., Howard, A. W., Isaacson, H., Marcy, G. W., Cargile, P. A., et al. (2017). The California-Kepler Survey. III. A gap in the radius distribution of small planets. *The Astronomical Journal, 154*(3), 109.

McKinney, W. (2010). Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference* (pp. 56–61).

NASA Exoplanet Archive. (2026). *Kepler Objects of Interest, Cumulative table* [Data set]. NASA Exoplanet Science Institute, Caltech/IPAC. Retrieved December 5, 2026, from https://exoplanetarchive.ipac.caltech.edu

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Shallue, C. J., & Vanderburg, A. (2018). Identifying exoplanets with deep learning: A five-planet resonant chain around Kepler-80 and an eighth planet around Kepler-90. *The Astronomical Journal, 155*(2), 94.

Thompson, S. E., Coughlin, J. L., Hoffman, K., Mullally, F., Christiansen, J. L., Burke, C. J., et al. (2018). Planetary candidates observed by Kepler. VIII. A fully automated catalog with measured completeness and reliability based on Data Release 25. *The Astrophysical Journal Supplement Series, 235*(2), 38.
