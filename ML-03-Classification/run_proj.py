"""Run the complete London smart-meter classification experiment."""
from argparse import ArgumentParser

from decision_tree import train_baseline
from dt_test import evaluate
from fine_tune import tune_tree
from load_data import add_data_arguments
from plot_data import make_plots
from preprocess import prepare_splits


def main():
    parser = ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    args = parser.parse_args()
    splits, summary = prepare_splits(args)
    print("Training baseline tree")
    train_baseline(splits, summary)
    print("Tuning on chronological validation data")
    print(tune_tree(splits, summary))
    print("Evaluating on held-out test data")
    evaluate(splits, summary)
    make_plots()
    print("Saved models, CSV results and figures.")


if __name__ == "__main__":
    main()
