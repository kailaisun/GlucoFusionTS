"""Table 2 traditional baselines. The caller fits a new estimator per horizon."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted

from lib.multimodal_dataset import HISTORY, HORIZONS

CLASSICAL_NAMES = ("linear", "rf", "gb", "lightgbm", "arima")


class PooledARIMA(RegressorMixin, BaseEstimator):
    """ARIMA(5,1,0) without drift, fitted by pooled conditional least squares.

    A fixed order avoids per-test-participant AutoARIMA fitting. Each training
    history contributes its own difference sequences. No lag spans a window
    boundary. The future glucose target is not an observed lag. Forecasts
    recursively integrate predicted differences from each observed origin.
    """

    order = 5

    def __init__(self, horizon):
        self.horizon = horizon

    @staticmethod
    def _histories(x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != HISTORY or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected a finite batch of 96-point histories")
        return x

    def fit(self, x, y):
        x = self._histories(x)
        if np.shape(y) != (len(x),):
            raise ValueError("Each training history needs a scalar target")
        # Estimate only from the horizon's eligible training histories. Never
        # append y at t+h as if it were the next five-minute observation.
        sequences = sliding_window_view(np.diff(x, axis=1), self.order + 1, axis=1)
        design = sequences.reshape(-1, self.order + 1)
        self.coef_ = np.linalg.lstsq(design[:, :-1], design[:, -1], rcond=None)[0]
        return self

    def predict(self, x):
        check_is_fitted(self, "coef_")
        x = self._histories(x)
        lags = np.diff(x[:, -self.order - 1 :], axis=1)
        prediction = x[:, -1].copy()
        for _ in range(self.horizon // 5):
            delta = lags @ self.coef_
            prediction += delta
            lags = np.column_stack((lags[:, 1:], delta))
        return prediction


def build_classical(name, horizon, seed):
    if horizon not in HORIZONS:
        raise ValueError(f"Invalid forecast horizon {horizon}")
    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=seed, n_jobs=4
        )
    if name == "gb":
        return GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=seed,
        )
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            max_depth=6,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=1.0,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        )
    if name == "arima":
        return PooledARIMA(horizon)
    raise ValueError(f"Unknown classical baseline {name}")
