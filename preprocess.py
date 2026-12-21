"""Prepare chronological, household-relative next-slot classification examples."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from load_data import ROOT, load_data

FEATURES = ["energy_now", "lag_30m", "lag_24h", "lag_7d", "target_slot", "weekday", "is_weekend"]
CLASS_NAMES = ["Low", "Medium", "High"]
START = pd.Timestamp("2013-01-01")
END = pd.Timestamp("2014-02-01")


def prepare_data(raw, households=10):
    if households < 1:
        raise ValueError("--households must be positive")
    raw_count = len(raw)
    data = raw.dropna(subset=["household", "timestamp", "energy"]).copy()
    data = data[(data.energy >= 0) & (data.timestamp >= START) & (data.timestamp < END)]
    data = data.drop_duplicates(["household", "timestamp"], keep="first")
    counts = data.groupby("household").size().rename("count").reset_index()
    selected = counts.sort_values(["count", "household"], ascending=[False, True]).head(households)["household"]
    data = data[data.household.isin(selected)].sort_values(["household", "timestamp"]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No valid readings in the selected date range")

    grouped = data.groupby("household", sort=False)
    data["energy_now"] = data.energy
    step = pd.Timedelta(minutes=30)
    for name, shift in [("lag_30m", 1), ("lag_24h", 48), ("lag_7d", 336)]:
        data[name] = grouped.energy.shift(shift)
        past_time = grouped.timestamp.shift(shift)
        data.loc[data.timestamp - past_time != shift * step, name] = np.nan
    data["target_energy"] = grouped.energy.shift(-1)
    data["target_time"] = grouped.timestamp.shift(-1)
    data = data[data.target_time - data.timestamp == step].dropna(subset=FEATURES[:4] + ["target_energy"])
    data = data.sort_values(["target_time", "household"]).reset_index(drop=True)
    times = data.target_time.drop_duplicates().sort_values().reset_index(drop=True)
    if len(times) < 100:
        raise ValueError("Not enough continuous readings for chronological splits")
    validation_start = times.iloc[int(len(times) * 0.70)]
    test_start = times.iloc[int(len(times) * 0.85)]
    initial_train = data[data.target_time < validation_start]
    thresholds = initial_train.groupby("household").target_energy.quantile([1 / 3, 2 / 3]).unstack()
    thresholds.columns = ["low_cut", "high_cut"]
    thresholds = thresholds[thresholds.low_cut < thresholds.high_cut]
    if thresholds.empty:
        raise ValueError("No households have distinct training quantiles")
    data = data.join(thresholds, on="household", how="inner")
    data["label"] = np.select(
        [data.target_energy <= data.low_cut, data.target_energy > data.high_cut], [0, 2], default=1
    ).astype(int)
    data["target_slot"] = data.target_time.dt.hour * 2 + data.target_time.dt.minute // 30
    data["weekday"] = data.target_time.dt.dayofweek
    data["is_weekend"] = (data.weekday >= 5).astype(int)
    splits = {
        "train": data[data.target_time < validation_start].copy(),
        "validation": data[(data.target_time >= validation_start) & (data.target_time < test_start)].copy(),
        "test": data[data.target_time >= test_start].copy(),
    }
    if any(part.empty for part in splits.values()):
        raise ValueError("A chronological split is empty")
    summary = {
        "raw_rows": raw_count,
        "requested_households": households,
        "used_households": len(thresholds),
        "window_start": str(START.date()),
        "window_end_exclusive": str(END.date()),
        "validation_start": str(validation_start),
        "test_start": str(test_start),
        "rows": {name: len(part) for name, part in splits.items()},
        "class_counts": {
            name: {CLASS_NAMES[int(k)]: int(v) for k, v in part.label.value_counts().sort_index().items()}
            for name, part in splits.items()
        },
    }
    return splits, thresholds, summary


def prepare_splits(args):
    splits, thresholds, summary = prepare_data(load_data(args.data, args.download), args.households)
    digest = hashlib.sha256()
    with Path(args.data).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    summary["source_sha256"] = digest.hexdigest()
    output = ROOT / "result_csv"
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / "model").mkdir(exist_ok=True)
    thresholds.to_csv(ROOT / "model" / "household_thresholds.csv", index_label="household")
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return splits, summary


if __name__ == "__main__":
    from argparse import ArgumentParser
    from load_data import add_data_arguments
    parser = ArgumentParser()
    add_data_arguments(parser)
    _, summary = prepare_splits(parser.parse_args())
    print(json.dumps(summary, indent=2))
