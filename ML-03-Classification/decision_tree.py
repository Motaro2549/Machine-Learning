"""Train the reference Decision Tree and save it locally."""
from argparse import ArgumentParser

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from load_data import ROOT, add_data_arguments
from preprocess import FEATURES, prepare_splits

MODEL_DIR = ROOT / "model"
BASE_PARAMS = {"max_depth": 5, "min_samples_leaf": 20, "class_weight": "balanced", "random_state": 42}


def combined_training(splits):
    return pd.concat([splits["train"], splits["validation"]], ignore_index=True)


def save_tree(model, name, params, summary):
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "features": FEATURES, "params": params, "source_sha256": summary["source_sha256"],
         "rows": summary["rows"]},
        MODEL_DIR / f"{name}.joblib",
    )


def train_baseline(splits, summary):
    train = combined_training(splits)
    model = DecisionTreeClassifier(**BASE_PARAMS)
    model.fit(train[FEATURES], train.label)
    save_tree(model, "decision_tree", BASE_PARAMS, summary)
    return model


if __name__ == "__main__":
    parser = ArgumentParser()
    add_data_arguments(parser)
    splits, summary = prepare_splits(parser.parse_args())
    train_baseline(splits, summary)
    print("Saved model/decision_tree.joblib")
