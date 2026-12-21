"""Generate figures from the CSV results produced by dt_test.py and fine_tune.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from load_data import ROOT

CSV_DIR = ROOT / "result_csv"
PLOT_DIR = ROOT / "result_plot"


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_plots():
    PLOT_DIR.mkdir(exist_ok=True)
    profile = pd.read_csv(CSV_DIR / "hourly_profile.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(profile.target_slot / 2, profile.mean_kwh, color="#1976a3", marker=".", linewidth=2)
    ax.set(xlabel="Time of day (hour)", ylabel="Mean energy (kWh / half-hour)",
           title="Average observed consumption by time of day")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25)
    save_figure(fig, "1_hourly_profile.png")

    scores = pd.read_csv(CSV_DIR / "evaluation.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    scores[["accuracy", "balanced_accuracy", "macro_f1"]].plot.bar(ax=ax, rot=0,
                                                                 color=["#2878a5", "#e19c24", "#29946b"])
    ax.set(ylabel="Score", ylim=(0, 1), title="Test-set model comparison")
    ax.legend(["Accuracy", "Balanced accuracy", "Macro F1"], loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, "2_model_comparison.png")

    matrix = pd.read_csv(CSV_DIR / "confusion_tuned.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix.values, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Count")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=matrix.columns, yticklabels=matrix.index,
           xlabel="Predicted class", ylabel="True class", title="Tuned tree: test confusion matrix")
    for i in range(3):
        for j in range(3):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:,}", ha="center", va="center",
                    color="white" if value > matrix.values.max() / 2 else "black")
    save_figure(fig, "3_confusion_matrix.png")

    importance = pd.read_csv(CSV_DIR / "feature_importance.csv").sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(importance.feature, importance.importance, color="#29946b")
    ax.set(xlabel="Impurity-based importance", title="Tuned tree feature importance")
    ax.grid(axis="x", alpha=0.25)
    save_figure(fig, "4_feature_importance.png")

    tuning = pd.read_csv(CSV_DIR / "tuning_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for leaf, group in tuning.groupby("min_samples_leaf"):
        group = group.sort_values("max_depth")
        ax.plot(group.max_depth, group.validation_macro_f1, marker="o", label=f"Min leaf {leaf}")
    ax.set(xlabel="Maximum tree depth", ylabel="Validation macro F1", title="Parameter tuning")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(fig, "5_tuning.png")


if __name__ == "__main__":
    make_plots()
    print(f"Figures saved to {PLOT_DIR}")
