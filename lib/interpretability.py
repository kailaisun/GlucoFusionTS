"""Spectrogram masking and temporal overlap on held-out windows."""

import hashlib

import numpy as np
from torch.utils.data import DataLoader

from lib.engine import Inputs, errors, predictions
from lib.images import SIZE, render

BOX = 56
DRAWS = 3
CHANGE = 70
WIDTH = 6  # 30 minutes of input history
TOLERANCE = 4  # 20 minutes on each side, one STFT hop


def region(gray, kind, key=""):
    if gray.shape != (SIZE, SIZE):
        raise ValueError("Expected a square spectrogram at encoder resolution")
    if kind in {f"random_{i}" for i in range(DRAWS)}:
        seed = hashlib.sha256(f"{key}|{kind}".encode()).digest()[:4]
        rng = np.random.default_rng(int.from_bytes(seed, "little"))
        y, x = rng.integers(0, SIZE - BOX + 1, size=2)
    elif kind in ("high", "low"):
        ii = np.pad(gray.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        sums = ii[BOX:, BOX:] - ii[:-BOX, BOX:] - ii[BOX:, :-BOX] + ii[:-BOX, :-BOX]
        pos = np.argmax(sums) if kind == "high" else np.argmin(sums)
        y, x = np.unravel_index(pos, sums.shape)
    else:
        raise ValueError("Unknown mask")
    return int(y), int(x)


class MaskedInputs(Inputs):
    def __init__(self, windows, variant):
        super().__init__(windows, "glucoimg")
        self.variant = variant

    def pixels(self, i, seq):
        rgb = super().pixels(i, seq)
        gray = rgb[:, :, 0]
        key = f"{self.windows.subject[i]}|{self.windows.origin[i]}"
        y, x = region(gray, self.variant, key)
        rgb[y : y + BOX, x : x + BOX] = round(float(np.median(gray)))
        return rgb


def overlap(windows, *, measured_only=False):
    """Future glucose defines strata only. No future values affect model inputs."""
    delta = windows.y_raw - windows.x_raw[:, -1]
    eligible = windows.measured if measured_only else np.ones(len(windows), dtype=bool)
    result = {}
    for label, sign in (("rise", 1), ("fall", -1)):
        selected = np.flatnonzero(eligible & (delta * sign >= CHANGE))
        hits = 0
        for i in selected:
            history = windows.x_raw[i]
            start = int(np.argmax(sign * (history[WIDTH:] - history[:-WIDTH])))
            scale = SIZE / (len(history) - 1)
            left = max(0, start - TOLERANCE) * scale
            right = min(len(history) - 1, start + WIDTH + TOLERANCE) * scale
            gray = np.asarray(render(windows.x[i], "spectrogram"))[:, :, 0]
            _, x = region(gray, "high")
            hits += int(min(right, x + BOX) > max(left, x))
        result[label] = dict(
            windows=len(selected),
            hits=hits,
            percent=100 * hits / len(selected) if len(selected) else None,
        )
    return result


def error_summary(residuals):
    return dict(
        mae_mgdl=float(np.mean(np.abs(residuals))),
        rmse_mgdl=float(np.sqrt(np.mean(np.square(residuals)))),
    )


def analyze(net, windows, batch, device):
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Interpretation requires a frozen evaluation checkpoint")
    variants = {
        "original": [None],
        "low": ["low"],
        "random": [f"random_{i}" for i in range(DRAWS)],
        "high": ["high"],
    }
    metrics, measured = {}, {}
    for name, masks in variants.items():
        residuals = []
        for mask in masks:
            data = Inputs(windows, "glucoimg") if mask is None else MaskedInputs(windows, mask)
            pred = predictions(net, DataLoader(data, batch_size=batch, shuffle=False), device)
            residuals.append(errors(windows, pred))
        # Average losses across random masks before computing RMSE.
        residuals = np.stack(residuals)
        metrics[name] = error_summary(residuals)
        if windows.measured.any():
            measured[name] = error_summary(residuals[:, windows.measured])
    return dict(
        box_pixels=BOX,
        fill="image median",
        random_draws=DRAWS,
        change_threshold_mgdl=CHANGE,
        transition_minutes=WIDTH * 5,
        tolerance_minutes=TOLERANCE * 5,
        windows=len(windows),
        masking=metrics,
        overlap=overlap(windows),
        measured_targets_only=dict(
            windows=int(windows.measured.sum()),
            masking=measured,
            overlap=overlap(windows, measured_only=True),
        )
        if measured
        else None,
    )


def _aggregate(reports):
    """Give horizons equal weight for errors. Pool overlap counts across forecast targets."""
    pooled = {}
    for label in ("rise", "fall"):
        n = sum(row["overlap"][label]["windows"] for row in reports)
        hits = sum(row["overlap"][label]["hits"] for row in reports)
        pooled[label] = dict(windows=n, hits=hits, percent=100 * hits / n if n else None)
    means = {}
    for kind in reports[0]["masking"]:
        means[kind] = {
            metric: float(np.mean([r["masking"][kind][metric] for r in reports]))
            for metric in ("mae_mgdl", "rmse_mgdl")
        }
    return dict(mean_across_horizons=means, pooled_target_overlap=pooled)


def aggregate(reports):
    result = _aggregate(reports)
    measured = [r["measured_targets_only"] for r in reports]
    result["measured_targets_only"] = _aggregate(measured) if all(measured) else None
    return result
