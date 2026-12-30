import io
import unittest
from importlib.util import find_spec

import joblib
import numpy as np
from sklearn.exceptions import NotFittedError

from lib.classical import CLASSICAL_NAMES, build_classical
from lib.multimodal_dataset import HORIZONS


class ClassicalTests(unittest.TestCase):
    def test_scalar_regression_and_frozen_prediction(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(127, 96))
        y = x[:, -1] - x[:, -4]
        held = rng.normal(size=(6, 96))
        for name in CLASSICAL_NAMES:
            with self.subTest(name=name):
                if name == "lightgbm" and find_spec("lightgbm") is None:
                    self.skipTest("Optional LightGBM package unavailable")
                model = build_classical(name, 15, 0)
                self.assertIs(model.fit(x, y), model)
                pred = model.predict(held)
                self.assertEqual(pred.shape, (len(held),))
                self.assertTrue(np.isfinite(pred).all())
                if name == "linear":
                    np.testing.assert_allclose(pred, held[:, -1] - held[:, -4], atol=1e-10)
                checkpoint = io.BytesIO()
                joblib.dump(model, checkpoint)
                checkpoint.seek(0)
                restored = joblib.load(checkpoint)
                np.testing.assert_allclose(restored.predict(held[:1]), pred[:1], atol=1e-10)
                np.testing.assert_allclose(restored.predict(held[::-1]), pred[::-1], atol=1e-10)

    def test_arima_forecast_offset_and_independent_windows(self):
        # The large level shifts would contaminate lags if rows were flattened.
        x = np.arange(96) + np.array([0, 10_000, -40_000])[:, None]
        held = np.stack((np.arange(96), np.arange(96)[::-1], np.full(96, 50)))
        for h in HORIZONS:
            with self.subTest(horizon=h):
                model = build_classical("arima", h, 0)
                with self.assertRaises(NotFittedError):
                    model.predict(held)
                model.fit(x, x[:, -1] + h // 5)
                params = model.coef_.copy()
                np.testing.assert_allclose(model.predict(held), [95 + h // 5, -h // 5, 50], atol=1e-10)
                np.testing.assert_array_equal(model.coef_, params)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            build_classical("linear", 5, 0)
        with self.assertRaises(ValueError):
            build_classical("unknown", 15, 0)
        arima = build_classical("arima", 15, 0)
        with self.assertRaises(ValueError):
            arima.fit(np.zeros((4, 95)), np.zeros(4))
        with self.assertRaises(ValueError):
            arima.fit(np.zeros((4, 96)), np.zeros((4, 2)))
