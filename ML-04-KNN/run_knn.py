"""Classify hourly household electricity use with a leakage-aware KNN workflow."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "_evaluation"
PREDICTIONS_DIR = ROOT / "_result"
FIGURES_DIR = ROOT / "_plot_result"
DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/uciml/electric-power-consumption-data-set"
LABELS = ["Low", "Medium", "High"]
FEATURES = [
    "Global_reactive_power", "Voltage", "Sub_metering_1",
    "Sub_metering_2", "Sub_metering_3", "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos",
]
K_CANDIDATES = [5, 11, 21, 31]


def get_data_file() -> Path:
    """Find the Kaggle TXT file; extract a local ZIP or download it on demand."""
    DATA_DIR.mkdir(exist_ok=True)
    txt_files = sorted(DATA_DIR.glob("*.txt"))
    if txt_files:
        return txt_files[0]
    zip_files = sorted(DATA_DIR.glob("*.zip"))
    if not zip_files:
        try:
            from urllib.request import urlopen

            archive = DATA_DIR / "electric-power-consumption.zip"
            with urlopen(DATA_URL, timeout=60) as response, archive.open("wb") as out:
                out.write(response.read())
            zip_files = [archive]
        except Exception as exc:
            raise RuntimeError(
                "Could not download the public Kaggle file. Download the dataset ZIP "
                "manually and place it in the data/ folder."
            ) from exc
    with zipfile.ZipFile(zip_files[0]) as archive:
        matches = [n for n in archive.namelist() if n.lower().endswith(".txt")]
        if not matches:
            raise ValueError("The dataset ZIP does not contain the expected TXT file.")
        archive.extract(matches[0], DATA_DIR)
        return DATA_DIR / matches[0]


def prepare_hourly(path: Path) -> pd.DataFrame:
    """Parse minute data, aggregate complete-enough hours, and create time features."""
    raw = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)
    stamp = pd.to_datetime(raw["Date"] + " " + raw["Time"],
                           format="%d/%m/%Y %H:%M:%S", errors="coerce")
    values = raw.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")
    values.index = stamp
    values = values.loc[values.index.notna()].sort_index()
    values = values.loc[~values.index.duplicated(keep="first")]

    hourly = values.resample("h").mean()
    valid = values["Global_active_power"].resample("h").count()
    hourly = hourly.loc[valid >= 45].copy()
    hourly["valid_minutes"] = valid.loc[hourly.index]
    hour = hourly.index.hour
    weekday = hourly.index.dayofweek
    hourly["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    hourly["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    hourly["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    hourly.index.name = "timestamp"
    return hourly


def chronological_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split older records for training and newer records for validation and test."""
    first = int(len(data) * 0.60)
    second = int(len(data) * 0.80)
    return data.iloc[:first].copy(), data.iloc[first:second].copy(), data.iloc[second:].copy()


def make_labels(power: pd.Series, cuts: list[float]) -> pd.Series:
    return pd.cut(power, [-np.inf, *cuts, np.inf], labels=LABELS,
                  right=False).astype("string")


def fit_and_evaluate(hourly: pd.DataFrame) -> dict[str, object]:
    train, validation, test = chronological_split(hourly)
    # Boundaries are estimated only from training labels; future periods do not affect them.
    cuts = train["Global_active_power"].quantile([1 / 3, 2 / 3]).tolist()
    y_train = make_labels(train["Global_active_power"], cuts)
    y_validation = make_labels(validation["Global_active_power"], cuts)
    y_test = make_labels(test["Global_active_power"], cuts)

    tuning_rows: list[dict[str, float | int]] = []
    for k in K_CANDIDATES:
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              KNeighborsClassifier(n_neighbors=k, weights="distance",
                                                   metric="minkowski", p=2, n_jobs=1))
        model.fit(train[FEATURES], y_train)
        prediction = model.predict(validation[FEATURES])
        tuning_rows.append({"k": k, "validation_accuracy": accuracy_score(y_validation, prediction),
                            "validation_macro_f1": f1_score(y_validation, prediction,
                                                            labels=LABELS, average="macro",
                                                            zero_division=0)})
    tuning = pd.DataFrame(tuning_rows)
    # Stable tie break: keep the smaller K when validation macro-F1 is equal.
    best_k = int(tuning.sort_values(["validation_macro_f1", "k"],
                                    ascending=[False, True]).iloc[0]["k"])
    final_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                KNeighborsClassifier(n_neighbors=best_k, weights="distance",
                                                     metric="minkowski", p=2, n_jobs=1))
    final_model.fit(train[FEATURES], y_train)
    prediction = final_model.predict(test[FEATURES])

    RESULTS_DIR.mkdir(exist_ok=True)
    PREDICTIONS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    tuning.to_csv(RESULTS_DIR / "k_validation_scores.csv", index=False)
    pd.DataFrame({"actual": y_test, "predicted": prediction}, index=test.index).to_csv(
        PREDICTIONS_DIR / "test_predictions.csv")
    pd.DataFrame(classification_report(y_test, prediction, labels=LABELS,
                                       output_dict=True, zero_division=0)).T.to_csv(
        RESULTS_DIR / "classification_report.csv")
    matrix = confusion_matrix(y_test, prediction, labels=LABELS)
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).rename_axis("actual").to_csv(
        RESULTS_DIR / "confusion_matrix.csv")
    summary = pd.DataFrame([{
        "best_k": best_k, "train_hours": len(train), "validation_hours": len(validation),
        "test_hours": len(test), "low_medium_cut_kw": cuts[0], "medium_high_cut_kw": cuts[1],
        "test_accuracy": accuracy_score(y_test, prediction),
        "test_macro_precision": precision_score(y_test, prediction, labels=LABELS,
                                                 average="macro", zero_division=0),
        "test_macro_recall": recall_score(y_test, prediction, labels=LABELS,
                                           average="macro", zero_division=0),
        "test_macro_f1": f1_score(y_test, prediction, labels=LABELS,
                                  average="macro", zero_division=0),
    }])
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    draw_figures(hourly, tuning, y_test, prediction, matrix)
    return {"summary": summary.iloc[0].to_dict(), "tuning": tuning}


def draw_figures(hourly: pd.DataFrame, tuning: pd.DataFrame, y_test: pd.Series,
                 prediction: np.ndarray, matrix: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    daily = hourly["Global_active_power"].resample("D").mean()
    axes[0].plot(daily.index, daily, color="#2878b5", linewidth=0.7)
    axes[0].set(title="Daily mean household active power", ylabel="Power (kW)")
    axes[0].grid(alpha=0.2)
    axes[1].plot(tuning["k"], tuning["validation_macro_f1"], marker="o", color="#e07a27")
    axes[1].set(title="Choose K using validation macro-F1", xlabel="K neighbors",
                ylabel="Macro-F1", xticks=tuning["k"], ylim=(0, 1))
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "data_and_k_selection.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("KNN test confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.axis("off")
    steps = ["Minute data\n+ timestamps", "Clean & aggregate\nhourly means", "Create 3 labels\nfrom train terciles",
             "Chronological\n60 / 20 / 20 split", "Impute + scale\n(train fit only)",
             "Tune K\n(validation macro-F1)", "Final test\n(metrics + matrix)"]
    xs = np.linspace(0.07, 0.93, len(steps))
    for i, (x, label) in enumerate(zip(xs, steps)):
        ax.text(x, 0.5, label, ha="center", va="center", fontsize=9,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#eef5fb",
                      "edgecolor": "#3778a8"}, transform=ax.transAxes)
        if i < len(steps) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.055, 0.5), xytext=(x + 0.055, 0.5),
                        xycoords=ax.transAxes, arrowprops={"arrowstyle": "->", "color": "#555"})
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "workflow.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="TXT or ZIP dataset path (optional)")
    args = parser.parse_args()
    file_path = args.data or get_data_file()
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as archive:
            name = next((n for n in archive.namelist() if n.lower().endswith(".txt")), None)
            if name is None:
                raise ValueError("The ZIP file contains no TXT dataset.")
            extracted = DATA_DIR / Path(name).name
            extracted.parent.mkdir(exist_ok=True)
            extracted.write_bytes(archive.read(name))
            file_path = extracted
    hourly = prepare_hourly(file_path)
    result = fit_and_evaluate(hourly)
    print("Experiment completed")
    print(pd.Series(result["summary"]).to_string())
    print(f"Outputs: {RESULTS_DIR}, {PREDICTIONS_DIR}, and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
