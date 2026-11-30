"""Render the README reconstruction figure from the archived aggregate table."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results = Path(__file__).resolve().parents[2] / "results" / "magnitude"
    with (results / "magnitude_metrics_by_pressed_count_1to19.csv").open(
        encoding="utf-8", newline=""
    ) as source:
        rows = list(csv.DictReader(source))

    counts = list(range(1, 20))
    cnn, median = (
        {int(row["pressed_sensor_count"]): row for row in rows
         if row["predictor"] == predictor}
        for predictor in ("N7B_magnitude_model", "global_training_median")
    )
    if sorted(cnn) != counts or sorted(median) != counts:
        raise ValueError("Expected both predictors at every pressed count from 1 to 19")

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8), layout="constrained")
    for axis, field, scale in (
        (axes[0], "signed_delta_mae", 1),
        (axes[1], "reconstructed_magnitude_mae_ohm", 0.001),
    ):
        for data, color, marker, label in (
            (cnn, "#B64B00", "o", "N7-B magnitude CNN"),
            (median, "#007A60", "s", "Global training-set median"),
        ):
            axis.plot(counts, [float(data[n][field]) * scale for n in counts],
                      color=color, marker=marker, markersize=4, label=label)
        axis.set_ylim(bottom=0)
    axes[0].set_ylabel("Signed-change MAE\n(dimensionless)")
    axes[0].legend(loc="upper right")
    axes[1].set_ylabel("Magnitude MAE (kΩ)")
    invalid = [
        100 * int(cnn[n]["invalid_reconstructed_entries"])
        / (n * int(cnn[n]["sample_count"]))
        for n in counts
    ]
    axes[2].plot(counts, invalid, color="#B64B00", marker="o", markersize=4)
    axes[2].set(ylabel="Negative magnitudes (%)", ylim=(0, 100),
                xlabel="Simultaneously pressed sensors", xticks=counts)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(results / "magnitude_reconstruction_performance_1to19.png", dpi=180)
    fig.savefig(results / "magnitude_reconstruction_performance_1to19.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
