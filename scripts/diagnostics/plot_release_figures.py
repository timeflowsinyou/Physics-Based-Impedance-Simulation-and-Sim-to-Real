"""Render release figures from public aggregate tables and the checked topology."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / name) for name in ("simulation", "training")]
from generate_simulation_curve_nodal_forward_50k import PHYSICAL_EDGES, ORIGINAL_PAIRS
from n7k11_dual_task_inference import N7_TOPOLOGIES

BLUE, ORANGE, GREEN = "#0072B2", "#B64B00", "#007A60"
MODELS = ("Load CNN", "Magnitude CNN")
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
NODE_XY = {n: ((n - 1) % 7, 1 - (n - 1) // 7) for n in range(1, 15)}


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def topology():
    # The documented hardware layout has two left-to-right rows, 1–7 and 8–14.
    xy = NODE_XY
    selected = N7_TOPOLOGIES["N7-B"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), layout="constrained")
    for ax, title, paths in zip(axes, (
        "(a) Physical network: 19 sensor impedances",
        "(b) Complete boundary configuration: 91 candidate pairs",
        "(c) N7-B: seven even-numbered nodes, 11 selected pairs",
    ), ((), ORIGINAL_PAIRS, selected)):
        for i, (u, v) in enumerate(PHYSICAL_EDGES, 1):
            x, y = zip(xy[u], xy[v])
            ax.plot(x, y, color=BLUE, lw=1.8, alpha=1 if not paths else .3)
            if not paths:
                ax.text(np.mean(x), np.mean(y) + .09, f"S{i}", ha="center",
                        color=BLUE, fontsize=8, bbox={"fc": "white", "ec": "none", "pad": 1})
        for u, v in paths:
            x, y = xy[u]
            xx, yy = xy[v]
            curve = np.linspace(0, 1)
            arc = (.15 + .07 * abs(xx - x)) * np.sin(np.pi * curve)
            direction = 1 if y + yy >= 1 else -1
            ax.plot(x + (xx-x)*curve, y + (yy-y)*curve + direction*arc,
                    color=ORANGE, ls="--", lw=.8 if ax is axes[1] else 1.4,
                    alpha=.24 if ax is axes[1] else .85)
        for n, (x, y) in xy.items():
            ax.scatter(x, y, s=240, color="#233143", zorder=4)
            ax.text(x, y, str(n), color="white", ha="center", va="center", zorder=5, fontsize=8)
        ax.set(xlim=(-.45, 6.45), ylim=(-.65, 1.65), title=title)
        ax.axis("off")
    save(fig, "network_topology")


def workflow():
    fig, ax = plt.subplots(figsize=(14, 5.2), layout="constrained")
    ax.set(xlim=(0, 14), ylim=(0, 5.2))
    ax.axis("off")
    lanes = [
        (3.4, BLUE, "SIMULATION TRAINING AND TEST", [
            "Sample load mass\nApply fitted R/C response\nCompute 19 intrinsic impedances",
            "Grounded nodal solve\n91 boundary impedances\nSelect N7-A or N7-B pairs",
            "11 × 3 relative features\nGrouped train/validation/test\nFit training-only scaling",
            "Shared residual CNN\n3 → 64 → 128 → 256\nTwo separately fitted variants",
            "19 state logits + 19 outputs\nLoad mass or magnitude change\nTest truth, baselines, validity",
        ]),
        (1.05, GREEN, "FROZEN EXPERIMENTAL INFERENCE", [
            "Measured at 100 kHz\n804 samples × 91 boundary pairs",
            "Raw or compensated\nSimulation or measured\nunloaded reference",
            "Same 11 × 3 features\nFrozen scaling\nCheck feature-domain shift",
            "Frozen N7-B CNNs\nSaved decision thresholds",
            "Classification against labels\nMagnitude plausibility\nReference and transfer limits",
        ]),
    ]
    centers = np.linspace(1.45, 12.55, 5)
    for y, color, heading, labels in lanes:
        ax.text(.2, y + .92, heading, color=color, weight="bold")
        for i, (x, label) in enumerate(zip(centers, labels)):
            ax.text(x, y, label, ha="center", va="center", fontsize=9, linespacing=1.45,
                    bbox={"boxstyle": "round,pad=.55", "fc": "white", "ec": color})
            if i:
                ax.annotate("", (x-1.22, y), (centers[i-1]+1.22, y),
                            arrowprops={"arrowstyle": "->", "color": color})
    ax.annotate("Frozen weights", (centers[3], 1.65), (centers[3], 2.67),
                ha="center", fontsize=8, arrowprops={"arrowstyle": "->"})
    save(fig, "research_workflow")


def simulation_classification():
    table = pd.read_csv(RESULTS / "simulation/classification_metrics_by_pressed_count_1to19.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    metrics = ("micro_f1", "macro_f1_all_19_sensors", "exact_match_accuracy",
               "minimum_per_sensor_pressed_recall")
    for ax, metric, title in zip(axes.flat, metrics, (
        "(a) Micro-F1", "(b) Macro-F1", "(c) Exact match", "(d) Minimum supported recall",
    )):
        for (key, label, color, marker) in zip(
            ("original_N7B_load_baseline", "N7B_magnitude_model"), MODELS,
            (BLUE, ORANGE), ("o", "s"),
        ):
            rows = table[table.model == key].sort_values("pressed_sensor_count")
            ax.plot(rows.pressed_sensor_count, rows[metric], marker=marker, ms=4,
                    color=color, label=label)
        ax.set(title=title, ylim=(0, 1.04), xticks=range(1, 20, 2))
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].legend(loc="lower left")
    fig.supxlabel("Simultaneously pressed sensors")
    save(fig, "simulation_classification")


def real_figures():
    root = RESULTS / "real_validation"
    table = pd.read_csv(root / "real_classification_metrics.csv")
    conditions = ("raw_sim_reference", "compensated_sim_reference", "compensated_real_reference")
    labels = ("Raw / simulated", "Compensated / simulated", "Compensated / measured")
    metrics = ("micro_f1", "macro_f1", "exact_match_accuracy")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    x = np.arange(3)
    for ax, metric, title in zip(axes, metrics, ("Micro-F1", "Macro-F1", "Exact match")):
        for i, (model, color) in enumerate(zip(("baseline", "magnitude"), (BLUE, ORANGE))):
            rows = table[(table.group == "all") & (table.model == model)].set_index("condition")
            ax.bar(x + (i-.5)*.35, rows.loc[list(conditions), metric], .35,
                   color=color, label=MODELS[i])
        ax.set(title=title, ylim=(0, 1), xticks=x, xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=26)
    axes[0].legend()
    save(fig, "real_classification")

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 3.5), layout="constrained")
    for ax, condition, label in zip(axes, conditions, labels):
        for i, (model, color) in enumerate(zip(("baseline", "magnitude"), (BLUE, ORANGE))):
            rows = table[(table.condition == condition) & (table.model == model)
                         & table.group.str.startswith("pressed_count_")].copy()
            rows["count"] = rows.group.str.rsplit("_", n=1).str[-1].astype(int)
            supported = rows[rows.samples > 1]
            ax.plot(supported["count"], supported.micro_f1, "o-", color=color, ms=4, label=MODELS[i])
            sparse = rows[rows.samples == 1]
            ax.scatter(sparse["count"], sparse.micro_f1, facecolors="none", edgecolors=color)
        ax.set(title=label, xlabel="Pressed sensors", xticks=range(1, 12, 2), ylim=(0, 1))
    axes[0].set_ylabel("Micro-F1")
    axes[0].legend()
    save(fig, "real_classification_by_count")

    sensor = pd.read_csv(root / "real_per_sensor_metrics.csv")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
    for ax, metric in zip(axes, ("precision", "recall")):
        for i, (model, color) in enumerate(zip(("baseline", "magnitude"), (BLUE, ORANGE))):
            rows = sensor[(sensor.condition == conditions[-1]) & (sensor.model == model)]
            rows = rows.set_index("sensor").loc[[f"S{n}" for n in range(1, 20)]]
            ax.bar(np.arange(19) + (i-.5)*.35, rows[metric], .35, color=color, label=MODELS[i])
        ax.set(ylabel=metric.capitalize(), ylim=(0, 1.04))
    axes[0].legend()
    axes[-1].set(xticks=range(19), xticklabels=rows.index)
    save(fig, "real_sensor_performance")

    shift = json.loads((root / "domain_shift_diagnostics.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for i, (key, label, color) in enumerate((
        ("component_fraction_outside_simulation_0p5_to_99p5_percentiles", "Feature components", BLUE),
        ("sample_fraction_with_any_component_outside", "Samples with ≥1 outlying component", GREEN),
    )):
        ax.bar(x+(i-.5)*.36, [100*shift[k][key] for k in conditions], .36, label=label, color=color)
    ax.set(ylabel="Outside simulation envelope (%)", xticks=x, xticklabels=labels, ylim=(0, 110))
    ax.legend()
    save(fig, "feature_domain_shift")


def response_and_errors():
    trace = pd.read_csv(RESULTS / "simulation/simulated_response_trace.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, layout="constrained")
    for ax, field, factor, label in zip(axes.flat,
        ("resistance_ohm", "capacitance_f", "magnitude_ohm", "phase_deg"),
        (.001, 1e12, .001, 1),
        ("Resistance (kΩ)", "Capacitance (pF)", "Intrinsic magnitude (kΩ)", "Phase (°)"),
    ):
        for (sensor, rows), color in zip(trace.groupby("sensor", sort=False), (BLUE, ORANGE, GREEN)):
            ax.plot(rows.load_kg, rows[field]*factor, "o-", color=color, ms=4, label=sensor)
        ax.set_ylabel(label)
        if field in ("resistance_ohm", "magnitude_ohm"):
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].legend()
    fig.supxlabel("Applied load mass (kg)")
    save(fig, "simulated_sensor_response")

    for name, unit in (("load", "kg"), ("magnitude", "dimensionless")):
        table = pd.read_csv(RESULTS / f"{name if name == 'magnitude' else 'simulation'}/{name}_prediction_summary.csv")
        counts = table[table.group == "pressed_count"]
        bins = table[table.group == "true_value_bin"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for field, color in zip(("mae", "rmse", "bias"), (BLUE, ORANGE, GREEN)):
            axes[0].plot(counts.x, counts[field], "o-", color=color, ms=4, label=field.upper())
        axes[0].axhline(0, color="0.6", lw=.7)
        axes[0].set(xlabel="Simultaneously pressed sensors", ylabel=f"Raw prediction error ({unit})",
                    xticks=range(1, 20, 2))
        axes[0].legend()
        axes[1].vlines(bins.x, bins.prediction_p10, bins.prediction_p90,
                       color=BLUE, label="Prediction spread (10th–90th percentile)")
        axes[1].scatter(bins.x, bins.mean_prediction, color=BLUE, s=18)
        limits = [min(bins.x.min(), bins.prediction_p10.min()), max(bins.x.max(), bins.prediction_p90.max())]
        axes[1].plot(limits, limits, "--", color="0.4", label="Identity")
        axes[1].set(xlabel=f"Mean true value in bin ({unit})", ylabel=f"Mean prediction ({unit})")
        axes[1].legend(fontsize=7)
        save(fig, f"{name}_prediction_diagnostics")


def sensor_maps():
    real = pd.read_csv(RESULTS / "real_validation/real_per_sensor_metrics.csv")
    real = real[real.condition == "compensated_real_reference"]
    magnitude = pd.read_csv(RESULTS / "magnitude/per_sensor_reconstruction.csv").set_index("sensor")
    panels = [
        ("(a) Load CNN · real recall", real[real.model == "baseline"].set_index("sensor").recall, "Recall", 1),
        ("(b) Magnitude CNN · real recall", real[real.model == "magnitude"].set_index("sensor").recall, "Recall", 1),
        ("(c) Magnitude CNN · simulated magnitude MAE",
         magnitude.magnitude_mae_ohm / 1000, "MAE (kΩ)", magnitude.magnitude_mae_ohm.max() / 1000),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.4), layout="constrained")
    for ax, (title, values, unit, vmax) in zip(axes, panels):
        norm = plt.Normalize(0, vmax)
        cmap = plt.get_cmap("viridis")
        for i, (u, v) in enumerate(PHYSICAL_EDGES, 1):
            name = f"S{i}"
            x, y = zip(NODE_XY[u], NODE_XY[v])
            ax.plot(x, y, lw=4, color=cmap(norm(values[name])))
            ax.text(np.mean(x), np.mean(y)+.13, name, ha="center", fontsize=8,
                    bbox={"fc": "white", "ec": "none", "pad": .6})
        ax.scatter(*zip(*NODE_XY.values()), color="#233143", s=13, zorder=3)
        ax.set(title=title, xlim=(-.2, 6.2), ylim=(-.2, 1.35))
        ax.axis("off")
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=unit)
    save(fig, "sensor_performance_maps")


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    FIGURES.mkdir(exist_ok=True)
    topology()
    workflow()
    simulation_classification()
    real_figures()
    response_and_errors()
    sensor_maps()


if __name__ == "__main__":
    main()
