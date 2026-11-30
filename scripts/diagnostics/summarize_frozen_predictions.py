"""Export public aggregate summaries from trusted, locally held prediction NPZs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(path, target, prediction, bins):
    with np.load(path, allow_pickle=False) as archive:
        pressed = archive["truth_binary"].astype(bool)
        truth = archive[target][pressed].astype(float)
        pred = archive[prediction][pressed].astype(float)
    count = np.broadcast_to(pressed.sum(1)[:, None], pressed.shape)[pressed]
    rows = []

    def record(group, mask, x=None):
        actual, predicted = truth[mask], pred[mask]
        if not len(actual):
            return
        error = predicted - actual
        rows.append({
            "group": group, "x": actual.mean() if x is None else x, "support": len(actual),
            "mae": np.abs(error).mean(), "rmse": np.sqrt(np.square(error).mean()),
            "bias": error.mean(), "mean_prediction": predicted.mean(),
            "prediction_p10": np.quantile(predicted, .1), "prediction_p90": np.quantile(predicted, .9),
        })

    for n in range(1, 20):
        record("pressed_count", count == n, n)
    for i, (lo, hi) in enumerate(zip(bins, bins[1:])):
        upper = truth <= hi if i == len(bins) - 2 else truth < hi
        record("true_value_bin", (truth >= lo) & upper)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-predictions", required=True, type=Path)
    parser.add_argument("--magnitude-predictions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("load", summarize(args.load_predictions, "truth_load_kg", "raw_load_kg",
                           np.linspace(0, 1, 11))),
        ("magnitude", summarize(args.magnitude_predictions, "truth_delta", "predicted_delta",
                               [-1, -.999, -.997, -.995, -.99, -.98, -.95, -.9, -.8, -.7, -.6, -.5, 1])),
    ):
        table.to_csv(args.output_dir / f"{name}_prediction_summary.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
