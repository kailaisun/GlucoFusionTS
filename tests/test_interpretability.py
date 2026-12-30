"""Interventions must not change the paired numerical input or clock."""

import unittest

import numpy as np
import torch
from torch import nn

from lib.engine import Inputs
from lib.images import SIZE
from lib.interpretability import BOX, MaskedInputs, aggregate, analyze, overlap, region
from tests.test_protocol import windows


class SequenceProbe(nn.Module):
    def forward(self, x, image, tod):
        return x[:, -1]


class InterventionTests(unittest.TestCase):
    def test_exact_extremes_and_random_control(self):
        field = np.full((SIZE, SIZE), 100, dtype=np.uint8)
        field[:BOX, :BOX] = 0
        field[-BOX:, -BOX:] = 255
        self.assertEqual(region(field, "low"), (0, 0))
        self.assertEqual(region(field, "high"), (SIZE - BOX, SIZE - BOX))
        where = region(field, "random_0", "A")
        self.assertEqual(where, region(field, "random_0", "A"))
        self.assertTrue(all(0 <= i <= SIZE - BOX for i in where))
        with self.assertRaises(ValueError):
            region(field, "invalid")

    def test_only_pixels_inside_box_change(self):
        w = windows("held")
        original = Inputs(w, "glucoimg")
        (seq, image, clock), target = original[3]
        for kind in ("low", "high", "random_0"):
            masked = MaskedInputs(w, kind)
            (x, rgb, tod), y = masked[3]
            self.assertTrue(torch.equal(seq, x) and torch.equal(clock, tod))
            self.assertEqual(target, y)
            self.assertLessEqual(int(torch.any(image != rgb, dim=0).sum()), BOX * BOX)
            if kind == "high":
                self.assertFalse(torch.equal(image, rgb))

    def test_target_strata_and_loss_aggregation(self):
        w = windows("held")
        w.y_raw = w.x_raw[:, -1] + np.array([70.0, -70.0, 69.999, -69.999])
        w.y = w.scaler.normalize(w.y_raw)
        self.assertEqual([g["windows"] for g in overlap(w).values()], [1, 1])
        with self.assertRaises(ValueError):
            analyze(SequenceProbe(), w, 2, "cpu")
        w.measured[0] = False
        r = analyze(SequenceProbe().eval(), w, 2, "cpu")
        for error in r["masking"].values():
            for metric, value in error.items():
                self.assertAlmostEqual(value, r["masking"]["original"][metric], places=10)
        summary = aggregate([r, r])
        self.assertEqual(summary["pooled_target_overlap"]["rise"]["windows"], 2)
        self.assertEqual(summary["mean_across_horizons"], r["masking"])
        self.assertEqual(r["measured_targets_only"]["windows"], 3)
        self.assertEqual(
            summary["measured_targets_only"]["pooled_target_overlap"]["rise"]["windows"], 0
        )
        self.assertEqual(
            summary["measured_targets_only"]["pooled_target_overlap"]["fall"]["windows"], 2
        )
