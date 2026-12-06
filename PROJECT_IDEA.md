# Project Idea

## Project Title

Real Planet or Cosmic Impostor? Using Machine Learning to Vet Kepler Exoplanet Candidates

## Problem or Research Question

> **Research Question:** Using only the transit and host-star measurements in NASA's Kepler KOI table, how accurately can a machine-learning model tell confirmed planets apart from false positives, compared with a baseline that always guesses "false positive"?

## Why This Project Matters

**My Motivation:**
NASA's Kepler telescope found about 9,500 repeating dips in starlight, but many of them are not planets. Eclipsing binary stars, background stars and instrument noise can all look like a planet passing in front of its star. Checking each signal with follow-up telescopes is slow and expensive, so a model that ranks which signals look most like real planets could help astronomers decide where to look first.

## Dataset

**Dataset Name:** Kepler Objects of Interest (KOI), Cumulative table

**Dataset Source:** NASA Exoplanet Archive (NASA / Caltech IPAC)

**Dataset Link:** https://exoplanetarchive.ipac.caltech.edu (downloaded through the archive's TAP API on 2026-12-05; exact query in `README.md`)

**What does the dataset contain?**
Each row is one Kepler Object of Interest: a repeating dip in a star's brightness. The table gives NASA's disposition for each signal (CONFIRMED, CANDIDATE or FALSE POSITIVE) along with the fitted transit measurements and host-star properties.

- **Number of rows:** 9,564
- **Number of columns:** 22 (selected from the full archive table)
- **Important features:** orbital period, transit depth, transit duration, impact parameter, planet radius, signal-to-noise ratio, star temperature, star radius
- **Target variable:** `koi_disposition` (CONFIRMED = 1, FALSE POSITIVE = 0; CANDIDATE rows are scored at the end, not used for training)

## What I Plan to Investigate

1. How do confirmed planets and false positives differ in size, depth, duration and orbit?
2. Which machine-learning model separates them best, compared with a majority-class baseline?
3. Which measurements does the model rely on most, and do they make physical sense?
4. What does the model predict for the 1,977 signals that are still unconfirmed?

## Planned Data Analysis

- [x] Data cleaning
- [x] Exploratory Data Analysis (EDA)
- [x] Data visualization
- [x] Descriptive statistics
- [x] Correlation analysis
- [x] Classification
- [ ] Regression
- [x] Machine learning
- [ ] Deep learning (not needed: the data is a small table of numbers, so simpler models fit the question better)

**Main tools:** Python, Pandas, NumPy, Matplotlib / Seaborn, Scikit-learn

## Machine Learning Plan

**Prediction Target:** confirmed planet (1) vs false positive (0)

**Possible Input Features:** orbital period, transit duration, transit depth, impact parameter, planet radius, equilibrium temperature, insolation, signal-to-noise ratio, number of transits, star temperature, surface gravity and radius, Kepler magnitude, plus two features I engineer (expected vs observed depth, signal-to-noise per transit). NASA's vetting flags and `koi_score` are left out because they were used to decide the labels (leakage).

**Models I may try:**
- [x] Logistic Regression
- [x] Decision Tree
- [x] K-Nearest Neighbors
- [x] Random Forest
- [ ] Linear Regression
- [ ] Neural Network
- [x] Other: majority-class baseline and gradient boosting

## How I Will Evaluate the Project

**Classification metrics:** Accuracy, Precision, Recall, F1-score, Confusion matrix (plus ROC AUC)

**Metrics I plan to use:**
1. F1 score for the planet class (main metric, because the classes are unbalanced: 37% planets)
2. Confusion matrix, to see which mistakes the model makes
3. Accuracy compared with the majority-class baseline

## Expected Results

**My Prediction / Hypothesis:**
I expect tree-based models (decision tree, random forest, gradient boosting) to beat logistic regression, because the rules that separate planets from impostors are probably not straight lines. I also expect planet radius and transit depth to be the strongest signs of a false positive, because eclipsing binary stars are bigger than planets and block more light.

## Possible Challenges

1. Planets around the same star could end up in both the training and test sets, which would make the score look better than it really is. I will split the data by host star.
2. Some columns (NASA's vetting flags) basically contain the answer, so I have to leave them out.
3. "Confirmed" planets are the ones that were easiest to confirm, so the model may not work as well on weak, unconfirmed signals.

## Project Deliverables

- [x] Clean dataset or documented data source
- [x] Jupyter Notebook
- [x] Data visualizations
- [x] Data analysis
- [x] Machine learning model
- [x] Model evaluation
- [x] README.md
- [x] DATA_DOCUMENTATION.md
- [x] Final report
- [x] Final presentation

## Simple Project Timeline

| Stage | Goal |
|---|---|
| 1 | Select idea and dataset |
| 2 | Understand and clean data |
| 3 | Explore and visualize |
| 4 | Baseline model |
| 5 | Improve and evaluate |
| 6 | Explain results and limitations |
| 7 | Complete GitHub documentation |
| 8 | Final report and presentation |

## Mentor Review

**Student Name:** Spencer J.

**Date:**

**Mentor Comments:**

---

**Project Status**
- [x] Idea proposed
- [ ] Dataset approved
- [ ] Project approved
- [ ] Ready to begin
