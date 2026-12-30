import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.signal.windows import tukey
from torch import nn

from lib.engine import Inputs, train_neural
from lib.images import REPRESENTATIONS, render, spectrogram
from lib.metrics import evaluate
from lib.multimodal_dataset import MinMax, Windows


def windows(subject):
    rows = []
    for i, y in enumerate((69.0, 70.0, 180.0, 181.0)):
        origin = np.datetime64("2021-02-01T00:00") + np.timedelta64(i * 6, "h")
        rows.append(
            dict(
                subject=subject,
                cohort="iglu",
                x_raw=np.linspace(50, 50 + i * 60, 96),
                y_raw=y,
                origin=origin,
                target_time=origin + np.timedelta64(15, "m"),
            )
        )
    return Windows(rows, MinMax(39.0, 401.0), 15)


class ProtocolTests(unittest.TestCase):
    def test_metrics_use_original_glucose_and_strict_thresholds(self):
        w = windows("held")
        pred = np.array([69.0, 69.0, 181.0, 181.0])
        frame, report = evaluate(w, (pred - 39.0) / 362.0)
        summary = report["pooled"]
        self.assertEqual(frame.range_group.to_list(), ["low", "moderate", "high", "high"])
        self.assertAlmostEqual(summary["mae_mgdl"], 0.5)
        self.assertAlmostEqual(summary["rmse_mgdl"], np.sqrt(0.5))
        for outcome in ("hypo", "hyper"):
            self.assertEqual(summary[outcome]["positive_windows"], 1)
            self.assertEqual(summary[outcome]["tp"], 1)
            self.assertEqual(summary[outcome]["fp"], 1)
            self.assertAlmostEqual(summary[outcome]["f1_pct"], 200 / 3)

    def test_interpolated_targets_are_separate_in_all_strata(self):
        w = windows("held")
        w.measured[:] = [False, True, True, True]
        _, report = evaluate(w, w.y)
        self.assertEqual(report["interpolated_targets"], 1)
        self.assertEqual(report["pooled"]["hypo"]["positive_windows"], 1)
        self.assertEqual(report["measured_targets_only"]["hypo"]["positive_windows"], 0)
        for group in ("cohort", "population", "range_group", "absolute_change"):
            strata = report["measured_strata"][group]
            self.assertEqual(sum(v["windows"] for v in strata.values() if v), 3)
        w.measured[:] = False
        _, report = evaluate(w, w.y)
        self.assertIsNone(report["measured_targets_only"])
        self.assertIsNone(report["measured_strata"])

    def test_float32_threshold_ties_and_adjacent_values(self):
        w = windows("held")
        frame, report = evaluate(w, w.y)
        for name in ("hypo", "hyper"):
            self.assertEqual(report["pooled"][name]["fp"], 0)
            self.assertEqual(report["pooled"][name]["fn"], 0)
        for threshold in (70.0, 180.0):
            encoded = w.scaler.normalize(threshold)
            left, right = [np.nextafter(encoded, np.float32(t)) for t in (0, 1)]
            raw = w.scaler.inverse([left, encoded, right])
            self.assertLess(raw[0], threshold)
            self.assertEqual(raw[1], threshold)
            self.assertGreater(raw[2], threshold)

    def test_inputs_use_same_history_and_true_clock(self):
        w = windows("held")
        np.testing.assert_allclose(w.tod, [[0, 1], [1, 0], [0, -1], [-1, 0]], atol=1e-6)
        batch = Inputs(w, "glucoimg")
        for i in range(len(w)):
            (x, image, tod), y = batch[i]
            (x_only,), y_only = Inputs(w, "seqonly")[i]
            torch.testing.assert_close(x, x_only)
            self.assertEqual(y, y_only)
            expected = np.asarray(render(x.numpy(), "spectrogram"))
            rgb = (image * batch.std + batch.mean).permute(1, 2, 0).numpy()
            np.testing.assert_allclose(rgb, expected / 255, atol=1e-6)
            np.testing.assert_array_equal(tod.numpy(), w.tod[i])

    def test_spectral_power_matches_direct_fourier_sum(self):
        x = np.linspace(0.1, 0.9, 96)
        win = tukey(16, 0.25, sym=False)
        expected = np.array(
            [
                [
                    np.log1p(
                        abs(
                            sum(x[i + t] * win[t] * np.exp(-2j * np.pi * k * t / 16) for t in range(16))
                        )
                        ** 2
                    )
                    for i in range(0, 81, 4)
                ]
                for k in range(9)
            ]
        )
        np.testing.assert_allclose(spectrogram(x), expected, atol=1e-12)
        for kind in REPRESENTATIONS:
            image = render(x, kind)
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (224, 224))

    def test_validation_early_stopping_and_restoration(self):
        train, val = windows("train"), windows("val")
        model = nn.Sequential(nn.Linear(96, 1), nn.Flatten(0))
        states = []

        def validate_candidate(net, loader, device):
            self.assertIs(loader.dataset.windows, val)
            states.append(net[0].weight.detach().clone())
            error = [3.0, 1.0, 1.0, 2.0, 1.0][len(states) - 1]
            return (val.y_raw + error - val.scaler.low) / (val.scaler.high - val.scaler.low)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("lib.engine.build_model", return_value=model),
            patch("lib.engine.predictions", side_effect=validate_candidate),
            patch("lib.engine.torch.optim.AdamW", wraps=torch.optim.AdamW) as adam,
        ):
            settings = dict(seed=3, epochs=8, patience=2, batch=4, device="cpu")
            stats = train_neural("seqonly", train, val, Path(folder), **settings)
            self.assertEqual(adam.call_args.kwargs, dict(lr=1e-4, weight_decay=1e-4))
            self.assertEqual(stats["best_epoch"], 2)
            self.assertEqual(len(stats["history"]), 4)
            torch.testing.assert_close(states[1], states[-1])
            self.assertFalse(torch.equal(states[3], states[-1]))
            with self.assertRaises(ValueError):
                train_neural("seqonly", train, train, Path(folder), **settings)
