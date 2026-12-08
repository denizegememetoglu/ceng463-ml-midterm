# CENG 463 Take-Home Midterm

Deniz Ege Memetoğlu, 343031001. CENG 463 Machine Learning, Fall 2026-27.

This repository holds the code and the outputs of the take-home midterm. The study answers five questions on two public datasets.

| Questions | Task | Dataset | Rows used |
|---|---|---|---|
| 1, 2, 4, 5 | Classification: is a car bought at auction a bad buy? | Carvana "kick", OpenML 41162 | 20,000, a stratified subsample of 72,983 |
| 3 | Regression: critical temperature of a superconductor in kelvin | Superconductivity, UCI 464 | 21,197, after 66 duplicate rows are dropped |

## Files

| Path | Content |
|---|---|
| `notebooks/01_data_and_leakage.ipynb` | Question 1: data audit, split, preprocessing, leakage demonstration |
| `notebooks/02_classifiers.ipynb` | Question 2: logistic regression, Naive Bayes, k-NN, class imbalance, error analysis |
| `notebooks/03_regression.ipynb` | Question 3: OLS, Ridge, Lasso, decision tree, residual analysis |
| `notebooks/04_trees_and_ensembles.ipynb` | Question 4: decision tree, random forest, AdaBoost, gradient boosting, LightGBM |
| `notebooks/05_robustness_and_selection.ipynb` | Question 5: robustness, bootstrap, model selection, final test |
| `src/common.py` | Data loading, splits, preprocessing and helpers shared by the notebooks |
| `tables/` | LaTeX tables. The files `qN_numbers.tex` hold the result numbers as LaTeX commands |
| `figures/` | Figures as vector PDF |
| `results/` | Selected settings and scores that one notebook passes to the next (JSON) |
| `requirements.txt` | Package versions |
| `run_all.sh` | Runs the five notebooks in order and logs the run times in `results/run_times.txt` |
| `report/` | The report: LaTeX source (`report.tex`, `references.bib`) and compiled PDF (`report.pdf`) |

The notebooks are saved with their outputs, so the results can be read without running anything.

## Setup

The study was run with Python 3.12.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```
./run_all.sh
```

The script runs the five notebooks in order and writes the tables, figures and result files again. The order matters: notebook 4 reads `results/q2.json`, and notebook 5 reads `results/q2.json` and `results/q4.json`.

The first run downloads the two datasets into `data/` (about 12 MB), so it needs an internet connection. Later runs read the local copies.

Every random step uses the seed 343031001, which is the student number.

Cross-validation runs in parallel worker processes. The default is 4 workers. The environment variable `N_JOBS` changes this number; it changes the run time, not the results:

```
N_JOBS=8 ./run_all.sh
```

Run times of the saved run, on the machine below with 8 workers:

| Notebook | Run time (s) |
|---|---|
| 1 | 95 |
| 2 | 306 |
| 3 | 69 |
| 4 | 2,482 |
| 5 | 106 |

Timing note: a single `run_all.sh` call produced the times of notebooks 1, 3, 4 and 5. The time of notebook 2 comes from a separate, later execution on the same machine. Before it, the `Parallel` import in `src/common.py` was switched to the scikit-learn wrapper, which keeps warnings of the worker processes out of the saved output. Both executions of notebook 2 wrote identical result files.

## Report

The report is in `report/`. It reads the tables from `tables/` and the figures from `figures/`, so the notebooks must have been run before it is compiled.

```
cd report && latexmk -pdf report.tex
```

## Environment

The saved run was made on a hosted CPU machine (Google Colab), because the full grid of notebook 4 takes long on a laptop.

| Item             | Value                                                                                           |
| ---------------- | ----------------------------------------------------------------------------------------------- |
| CPU              | AMD EPYC 7B12, 8 logical cores                                                                  |
| Memory           | 51 GB                                                                                           |
| GPU              | not used                                                                                        |
| Operating system | Linux 6.6.159+                                                                                  |
| Python           | 3.12.3                                                                                          |
| Packages         | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, lightgbm 4.7.0, matplotlib 3.11.2, jupyter 1.1.1 |

The same table is saved by notebook 1 as `tables/environment.tex`.

## Data sources

- Carvana "kick": OpenML dataset 41162, <https://www.openml.org/d/41162>. The data come from the Kaggle competition "Don't Get Kicked!".
- Superconductivity: UCI Machine Learning Repository, dataset 464, <https://archive.ics.uci.edu/dataset/464/superconductivty+data> (Hamidieh, 2018).
