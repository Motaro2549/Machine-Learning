"""Evaluate the saved trees and a majority-class baseline on the final period."""
from argparse import ArgumentParser
import json

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

from decision_tree import MODEL_DIR, combined_training
from load_data import ROOT, add_data_arguments
from preprocess import CLASS_NAMES, FEATURES, prepare_splits


def evaluate(splits, summary):
    out = ROOT / "result_csv"
    out.mkdir(exist_ok=True)
    test = splits["test"]
    train = combined_training(splits)
    dummy = DummyClassifier(strategy="most_frequent").fit(train[FEATURES], train.label)
    models = {"Majority": dummy}
    for name, filename in [("Decision Tree", "decision_tree"), ("Tuned Tree", "tuned_tree")]:
        artifact = joblib.load(MODEL_DIR / f"{filename}.joblib")
        if (artifact["source_sha256"] != summary["source_sha256"] or artifact["rows"] != summary["rows"]
                or artifact["features"] != FEATURES):
            raise ValueError("Saved model does not match this data configuration. Run run_proj.py again.")
        models[name] = artifact["model"]
    rows = []
    for name, model in models.items():
        pred = model.predict(test[FEATURES])
        precision, recall, f1, _ = precision_recall_fscore_support(
            test.label, pred, labels=[0, 1, 2], average="macro", zero_division=0
        )
        rows.append({"model": name, "accuracy": accuracy_score(test.label, pred),
                     "balanced_accuracy": balanced_accuracy_score(test.label, pred),
                     "macro_precision": precision, "macro_recall": recall, "macro_f1": f1})
        matrix = confusion_matrix(test.label, pred, labels=[0, 1, 2])
        filename = {"Majority": "majority", "Decision Tree": "baseline", "Tuned Tree": "tuned"}[name]
        pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(out / f"confusion_{filename}.csv")
        report = classification_report(test.label, pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(out / f"report_{filename}.csv")
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "evaluation.csv", index=False)
    tuned = models["Tuned Tree"]
    pd.DataFrame({"feature": FEATURES, "importance": tuned.feature_importances_}).sort_values(
        "importance", ascending=False
    ).to_csv(out / "feature_importance.csv", index=False)
    all_rows = pd.concat(splits.values(), ignore_index=True)
    all_rows.groupby("target_slot").target_energy.mean().reindex(range(48)).rename(
        "mean_kwh"
    ).to_csv(out / "hourly_profile.csv")
    print(scores.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return scores


if __name__ == "__main__":
    parser = ArgumentParser()
    add_data_arguments(parser)
    splits, summary = prepare_splits(parser.parse_args())
    evaluate(splits, summary)
