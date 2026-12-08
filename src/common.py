"""Shared code for the CENG 463 take-home midterm notebooks.

Data loading, the fixed splits, the preprocessing step, the metric table and
the output helpers live here, so every notebook uses the same ones.
"""

import os
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils.parallel import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    get_scorer,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    ParameterGrid,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# My student number. Every random step in the study uses this seed.
SEED = 343031001

# Parallel workers for cross-validation. The default is 4; the environment
# variable N_JOBS changes it. The results do not depend on this number.
N_JOBS = int(os.environ.get("N_JOBS", 4))

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
RESULTS = ROOT / "results"


# Classification data: Carvana "kick" (OpenML 41162)

KICK_TARGET = "IsBadBuy"
KICK_DROPPED = ["WheelTypeID", "VehYear", "VNZIP1", "BYRNO", "PurchDate"]
MMR_COLUMNS = [
    "MMRAcquisitionAuctionAveragePrice",
    "MMRAcquisitionAuctionCleanPrice",
    "MMRAcquisitionRetailAveragePrice",
    "MMRAcquisitonRetailCleanPrice",
    "MMRCurrentAuctionAveragePrice",
    "MMRCurrentAuctionCleanPrice",
    "MMRCurrentRetailAveragePrice",
    "MMRCurrentRetailCleanPrice",
]
PRICE_COLUMNS = MMR_COLUMNS + ["VehBCost"]
KICK_DERIVED = ["CostToMarket", "OdoPerYear"]
KICK_SAMPLE_SIZE = 20_000

# A category level seen in fewer training rows than this is merged into one
# "infrequent" level by the one-hot encoder.
MIN_FREQUENCY = 50

# Five stratified folds on the training part, the same for every classifier.
KICK_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_kick():
    """Return the raw kick table (72,983 rows) with the target as 0/1 integers."""
    table = fetch_openml(
        data_id=41162, as_frame=True, parser="liac-arff", data_home=DATA
    ).frame
    table[KICK_TARGET] = table[KICK_TARGET].astype(int)
    return table


def clean_kick(raw, derived=True):
    """Apply the fixed cleaning rules to the raw kick table.

    Each rule reads one row at a time. Nothing is learned from other rows, so
    the function is safe to run before the split.
    """
    table = raw.drop(columns=KICK_DROPPED)
    nominal = table.select_dtypes("category").columns
    table[nominal] = table[nominal].astype(object)
    table["Transmission"] = table["Transmission"].str.upper()
    # A price of 0 or 1 is a placeholder, not a real price. Treat it as missing.
    table[PRICE_COLUMNS] = table[PRICE_COLUMNS].mask(table[PRICE_COLUMNS].isin([0, 1]))
    return add_derived(table) if derived else table


def add_derived(table):
    """Compute the two derived features from the columns of `table`.

    CostToMarket is the purchase cost divided by the average auction price.
    OdoPerYear is the odometer reading per year of age; an age of 0 counts as 1.
    A derived feature is missing when one of its inputs is missing.
    """
    table["CostToMarket"] = (
        table["VehBCost"] / table["MMRAcquisitionAuctionAveragePrice"]
    )
    table["OdoPerYear"] = table["VehOdo"] / table["VehicleAge"].clip(lower=1)
    return table


def sample_kick(table):
    """Draw the 20,000-row stratified subsample used in the whole study."""
    sample, _ = train_test_split(
        table,
        train_size=KICK_SAMPLE_SIZE,
        stratify=table[KICK_TARGET],
        random_state=SEED,
    )
    return sample


def split_kick(sample):
    """Split the subsample 60/20/20 into training, validation and test rows."""
    train, rest = train_test_split(
        sample, train_size=0.6, stratify=sample[KICK_TARGET], random_state=SEED
    )
    validation, test = train_test_split(
        rest, train_size=0.5, stratify=rest[KICK_TARGET], random_state=SEED
    )
    return train, validation, test


def kick_partitions(derived=True):
    """Load, clean, subsample and split the kick data in one call."""
    return split_kick(sample_kick(clean_kick(load_kick(), derived=derived)))


def make_preprocessor(X, min_frequency=MIN_FREQUENCY):
    """Return the unfitted preprocessing step for the columns of X.

    Numeric columns: a missing value is replaced by the training median, then
    the column is standardised. A separate 0/1 column marks the missing cells
    of every numeric column that has missing values in the training rows.

    Categorical columns: a missing value becomes its own level. A level seen
    in fewer than `min_frequency` training rows is merged into one
    "infrequent" level. A level that was not seen in training goes to the
    infrequent level too, or to all zeros if the column has no such level.
    """
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    return ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric,
            ),
            ("miss", MissingIndicator(error_on_new=False), numeric),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="MISSING"),
                    OneHotEncoder(
                        min_frequency=min_frequency,
                        handle_unknown="infrequent_if_exist",
                        sparse_output=False,
                    ),
                ),
                categorical,
            ),
        ]
    )


# Model classes by name. A settings dict names its class under "estimator".
CLASSIFIERS = {
    model.__name__: model
    for model in (
        DummyClassifier,
        LogisticRegression,
        GaussianNB,
        BernoulliNB,
        KNeighborsClassifier,
        DecisionTreeClassifier,
        RandomForestClassifier,
        AdaBoostClassifier,
        GradientBoostingClassifier,
        LGBMClassifier,
    )
}


def build_classifier(settings, X):
    """Return the unfitted pipeline (preprocessing, then model) for one settings dict.

    `settings` holds the class name under "estimator" and the arguments of
    that class. The optional key "numeric_bins" changes the representation:
    the numeric columns are cut into that many quantile bins and one-hot
    encoded instead of being standardised, so every input column is 0/1.
    """
    arguments = dict(settings)
    model = CLASSIFIERS[arguments.pop("estimator")]
    bins = arguments.pop("numeric_bins", None)
    preprocessor = make_preprocessor(X)
    if bins:
        preprocessor.set_params(
            num__standardscaler=KBinsDiscretizer(
                n_bins=bins, encode="onehot-dense", strategy="quantile"
            )
        )
    return Pipeline([("preprocess", preprocessor), ("model", model(**arguments))])


# Metrics computed in cross-validation: the name used in the result tables and
# the name of the scikit-learn scorer.
CV_METRICS = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "accuracy": "accuracy"}


def score_fold(settings, X, y, train_rows, test_rows, train_scores):
    """Fit one setting on one training fold and score it on the held-out fold.

    The preprocessing step is part of the pipeline, so it is fitted on the
    training fold only. The scores come from the scikit-learn scorers named
    in CV_METRICS, the ones `cross_validate` uses for the same names.
    """
    started = time.perf_counter()
    model = build_classifier(settings, X).fit(X.iloc[train_rows], y.iloc[train_rows])
    scores = {"fit_time": time.perf_counter() - started}
    parts = {"test": test_rows, "train": train_rows} if train_scores else {"test": test_rows}
    for part, rows in parts.items():
        for scorer in CV_METRICS.values():
            scores[f"{part}_{scorer}"] = get_scorer(scorer)(model, X.iloc[rows], y.iloc[rows])
    return scores


def tune(grid, X, y, train_scores=False, n_jobs=N_JOBS):
    """Score every setting of a grid with the five fixed folds.

    Returns one row per setting: the settings, then the mean and the standard
    deviation of each metric over the folds. Each pair of a setting and a fold
    is one job, so the jobs can run on any number of workers and the scores
    stay the same.
    """
    grid_settings = list(ParameterGrid(grid))
    folds = list(KICK_CV.split(X, y))
    jobs = Parallel(n_jobs=n_jobs)(
        delayed(score_fold)(settings, X, y, train_rows, test_rows, train_scores)
        for settings in grid_settings
        for train_rows, test_rows in folds
    )
    rows = []
    for position, settings in enumerate(grid_settings):
        fold_jobs = jobs[position * len(folds) : (position + 1) * len(folds)]
        scores = {key: np.array([job[key] for job in fold_jobs]) for key in fold_jobs[0]}
        row = {"settings": settings, **settings}
        for metric, scorer in CV_METRICS.items():
            row[metric] = scores[f"test_{scorer}"].mean()
            row[f"{metric}_sd"] = scores[f"test_{scorer}"].std(ddof=1)
            if train_scores:
                row[f"train_{metric}"] = scores[f"train_{scorer}"].mean()
        row["fold_macro_f1"] = scores["test_f1_macro"].tolist()
        row["fit_seconds"] = scores["fit_time"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def source_columns(preprocessor, X):
    """Name the input column behind each output column of a fitted preprocessing step.

    One input column can produce several output columns (one-hot levels, a
    missing indicator). This list is used to add their values up per input column.
    """
    sources = []
    for name in preprocessor.get_feature_names_out():
        rest = name.split("__", 1)[1].removeprefix("missingindicator_")
        sources.append(
            max(
                (column for column in X.columns if rest == column or rest.startswith(column + "_")),
                key=len,
            )
        )
    return sources


def show_setting(value):
    """Write one setting value as short text. A float keeps its decimal point (1.0, not 1)."""
    if value is None:
        return "none"
    if isinstance(value, float):
        text = f"{value:g}"
        return text if "." in text or "e" in text else text + ".0"
    return str(value)


def search_space_table(grids, selected):
    """List the tuned settings of each model: the values tried and the selected value.

    `grids` maps a model name to its list of grids, `selected` maps it to the
    selected settings dict. A setting with one value is fixed and is not listed.
    """
    rows = []
    for name, model_grids in grids.items():
        for grid in model_grids:
            estimator = grid["estimator"][0]
            for key, values in grid.items():
                if key == "estimator" or len(values) == 1:
                    continue
                chosen = selected[name][key] if selected[name]["estimator"] == estimator else "-"
                rows.append(
                    (
                        name,
                        estimator,
                        key,
                        ", ".join(show_setting(value) for value in values),
                        show_setting(chosen),
                    )
                )
    return pd.DataFrame(rows, columns=["Model", "Estimator", "Setting", "Values", "Selected"])


def classification_scores(y_true, y_pred, y_score):
    """Return the metrics reported for every classifier.

    Class 1 (bad buy) is the positive class. `y_score` is the predicted
    probability of class 1 and is used for the two ranking metrics.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1.mean(),
        "precision_0": precision[0],
        "recall_0": recall[0],
        "f1_0": f1[0],
        "precision_1": precision[1],
        "recall_1": recall[1],
        "f1_1": f1[1],
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


# --------------------------------------------------------------------------
# Regression data: Superconductivity (UCI 464)
# --------------------------------------------------------------------------

SUPERCON_URL = (
    "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
)
SUPERCON_TARGET = "critical_temp"

# Five folds on the training part. Rows of one group stay in the same fold.
SUPERCON_CV = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_supercon():
    """Download the archive once and return the raw table with the formula.

    `train.csv` holds the 81 features and the target. `unique_m.csv` holds the
    chemical formula in its `material` column. The two files have the same row
    order; the target columns are compared before the formula is attached.
    """
    archive = DATA / "superconductivity.zip"
    if not archive.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(SUPERCON_URL, archive)
    with zipfile.ZipFile(archive) as files:
        table = pd.read_csv(files.open("train.csv"))
        formulas = pd.read_csv(files.open("unique_m.csv"))
    assert (table[SUPERCON_TARGET] == formulas[SUPERCON_TARGET]).all()
    table["material"] = formulas["material"]
    return table


def supercon_features(table):
    """Return the names of the 81 feature columns."""
    return [
        column
        for column in table.columns
        if column not in (SUPERCON_TARGET, "material", "group")
    ]


def group_supercon(raw):
    """Drop exact duplicate rows and give each feature vector a group id.

    Rows with the same 81 feature values get the same `group` value, so the
    split and the folds can keep them together.
    """
    features = supercon_features(raw)
    table = raw.drop_duplicates(subset=features + [SUPERCON_TARGET])
    table = table.reset_index(drop=True)
    table["group"] = table.groupby(features, sort=False).ngroup()
    return table


def split_supercon(table):
    """Split the grouped table about 60/20/20 without breaking a group."""
    first = GroupShuffleSplit(n_splits=1, train_size=0.6, random_state=SEED)
    train_rows, rest_rows = next(first.split(table, groups=table["group"]))
    rest = table.iloc[rest_rows]
    second = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=SEED)
    validation_rows, test_rows = next(second.split(rest, groups=rest["group"]))
    return table.iloc[train_rows], rest.iloc[validation_rows], rest.iloc[test_rows]


# --------------------------------------------------------------------------
# Figures, tables and numbers for the report
# --------------------------------------------------------------------------

# One colour per model, the same in every figure (Paul Tol's "muted" scheme,
# which stays readable for colour-blind readers).
MODEL_COLORS = {
    "Dummy": "#BBBBBB",
    "Logistic Regression": "#332288",
    "Naive Bayes": "#DDCC77",
    "k-NN": "#88CCEE",
    "Decision Tree": "#117733",
    "Random Forest": "#44AA99",
    "AdaBoost": "#CC6677",
    "Gradient Boosting": "#882255",
    "LightGBM": "#AA4499",
    "OLS": "#332288",
    "Ridge": "#999933",
    "Lasso": "#CC6677",
}

# Figure sizes in inches: one text column and the full page width of IEEEtran.
COLUMN = (3.5, 2.6)
WIDE = (7.16, 2.6)

plt.rcParams.update(
    {
        "figure.figsize": COLUMN,
        "figure.facecolor": "white",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)


def plot_confusion(ax, y_true, y_pred, label):
    """Draw a 2x2 confusion matrix with counts. `label` is written under the x-axis."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ax.imshow(matrix, cmap="Greys", vmin=0, vmax=matrix.sum())
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.sum() / 2 else "black",
            )
    ax.set_xticks([0, 1], ["Good buy", "Bad buy"])
    ax.set_yticks([0, 1], ["Good buy", "Bad buy"], rotation=90, va="center")
    ax.set_xlabel(f"Predicted class\n{label}")


def save_figure(fig, name):
    """Save a figure as a vector PDF in figures/<name>.pdf."""
    fig.savefig(FIGURES / f"{name}.pdf")


def mean_sd(mean, sd, digits=3):
    """Format a mean and its standard deviation as one LaTeX table cell."""
    return f"{mean:.{digits}f} $\\pm$ {sd:.{digits}f}"


def tex(value):
    """Turn one table cell into LaTeX text.

    Floats get three decimals. The characters _ % & # are escaped, unless the
    text already holds LaTeX code (a backslash or a dollar sign).
    """
    if isinstance(value, float):
        return f"{round(value, 3) + 0.0:.3f}"  # adding 0.0 turns -0.0 into 0.0
    text = str(value)
    if "\\" in text or "$" in text:
        return text
    for character in "_%&#":
        text = text.replace(character, "\\" + character)
    return text


def write_table(name, frame, column_format=None):
    """Save a DataFrame as a booktabs tabular in tables/<name>.tex.

    The index is not written. The caption and label belong in the report.
    """
    if column_format is None:
        column_format = "l" + "r" * (frame.shape[1] - 1)
    lines = [f"\\begin{{tabular}}{{{column_format}}}", "\\toprule"]
    lines.append(" & ".join(tex(column) for column in frame.columns) + " \\\\")
    lines.append("\\midrule")
    for row in frame.itertuples(index=False):
        lines.append(" & ".join(tex(value) for value in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def write_numbers(name, numbers):
    """Save result numbers as LaTeX commands in tables/<name>.tex.

    `numbers` maps a command name (letters only) to a (text, description)
    pair. The report uses these commands, so no result is typed by hand.
    """
    lines = []
    for command, (text, description) in numbers.items():
        assert command.isascii() and command.isalpha(), command
        lines.append(f"\\newcommand{{\\{command}}}{{{text}}}  % {description}")
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
