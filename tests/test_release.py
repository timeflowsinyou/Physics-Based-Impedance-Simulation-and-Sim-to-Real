"""Public integrity tests. Synthetic arrays are used for model and physics checks."""
import csv
import itertools
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / name) for name in ("simulation", "training")]
from generate_simulation_curve_nodal_forward_50k import (
    A_REDUCED, ORIGINAL_NODES, ORIGINAL_PAIRS, PHYSICAL_EDGES, nodal_forward_batch,
)
from n7k11_dual_task_inference import (
    N7K11DualHeadCNN, N7_TOPOLOGIES, raw_features, unordered_pair_indices,
)
from train_n7b_binary_intrinsic_magnitude import N7BMagnitudeCNN


def csv_rows(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ReleaseIntegrity(unittest.TestCase):
    def test_network_and_pair_order(self):
        self.assertEqual(ORIGINAL_NODES, [*range(1, 8), *range(14, 7, -1)])
        self.assertEqual(tuple(itertools.combinations(ORIGINAL_NODES, 2)), ORIGINAL_PAIRS)
        self.assertEqual(len(set(PHYSICAL_EDGES)), 19)
        self.assertEqual(set(itertools.chain.from_iterable(PHYSICAL_EDGES)), set(range(1, 15)))
        self.assertEqual(np.linalg.matrix_rank(A_REDUCED), 13)
        for pairs in N7_TOPOLOGIES.values():
            idx = unordered_pair_indices(np.asarray(ORIGINAL_PAIRS), pairs)
            self.assertEqual(len(set(idx)), 11)
            self.assertEqual([set(ORIGINAL_PAIRS[i]) for i in idx], list(map(set, pairs)))

    def test_forward_and_feature_conventions(self):
        z = np.full((1, 19), 100 - 25j)
        boundary = nodal_forward_batch(z, y_scale=1)
        np.testing.assert_allclose(nodal_forward_batch(2*z, y_scale=.001), 2*boundary)
        idx = unordered_pair_indices(np.asarray(ORIGINAL_PAIRS), N7_TOPOLOGIES["N7-B"])
        features = raw_features(2j*boundary, boundary[0], idx)
        self.assertEqual(features.shape, (1, 11, 3))
        np.testing.assert_allclose(features, np.broadcast_to([2, 1, 0], features.shape), atol=1e-12)

    def test_model_shapes(self):
        with torch.no_grad():
            for model in (N7K11DualHeadCNN(), N7BMagnitudeCNN()):
                self.assertEqual([tuple(x.shape) for x in model.eval()(torch.zeros(2, 11, 3))],
                                 [(2, 19), (2, 19)])

    def test_frozen_comparison_and_derived_summaries(self):
        rows = csv_rows("magnitude/magnitude_metrics_by_pressed_count_1to19.csv")
        series = {key: {int(r["pressed_sensor_count"]): float(r["signed_delta_mae"])
                        for r in rows if r["predictor"] == key}
                  for key in ("N7B_magnitude_model", "global_training_median")}
        cnn, median = series.values()
        self.assertEqual(set(cnn), set(range(1, 20)))
        self.assertEqual(set(cnn), set(median))
        self.assertEqual(sum(cnn[k] > median[k] for k in cnn), 13)
        derived = csv_rows("magnitude/magnitude_prediction_summary.csv")
        for row in derived:
            if row["group"] == "pressed_count":
                self.assertAlmostEqual(float(row["mae"]), cnn[int(float(row["x"]))], places=6)

    def test_documentation_links(self):
        for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            text = path.read_text(encoding="utf-8")
            self.assertEqual(sum(line.strip() == "$$" for line in text.splitlines()) % 2, 0)
            for src, link in re.findall(r'src="([^"]+)"|\]\(([^)]+)\)', text):
                target = src or link
                if "://" not in target and not target.startswith("#"):
                    self.assertTrue((path.parent / target.split("#")[0]).exists(), target)
