"""Evaluate in mg/dL using unscaled reference values."""

import numpy as np
import pandas as pd


def clarke_zones(reference, prediction):
    r, p = np.asarray(reference, float), np.asarray(prediction, float)
    z = np.full(r.shape, "B")
    z[((r < 70) | (r > 240)) & (p >= 70) & (p < 180)] = "D"
    z[((r >= 130) & (r <= 180) & (p < 1.4 * (r - 130))) | ((r > 70) & (p > 180) & (p > r + 110))] = "C"
    z[(np.abs(p - r) <= 0.2 * r) | ((r < 70) & (p < 70))] = "A"
    z[((r <= 70) & (p >= 180)) | ((r >= 180) & (p <= 70))] = "E"
    return z


def classification(actual, predicted):
    tp = int(np.count_nonzero(actual & predicted))
    n, alerts = int(actual.sum()), int(predicted.sum())
    return dict(
        positive_windows=n,
        predicted_positive_windows=alerts,
        tp=tp,
        fp=alerts - tp,
        fn=n - tp,
        recall_pct=100 * tp / n if n else None,
        f1_pct=200 * tp / (n + alerts) if n + alerts else None,
    )


def metrics(frame):
    y = frame.y_true.to_numpy()
    p = frame.y_pred.to_numpy()
    z = frame.clarke_zone.to_numpy()
    return dict(
        subjects=int(frame.subject.nunique()),
        windows=len(frame),
        mae_mgdl=float(np.mean(np.abs(p - y))),
        rmse_mgdl=float(np.sqrt(np.mean(np.square(p - y)))),
        zone_a_pct=float(100 * np.mean(z == "A")),
        zone_ab_pct=float(100 * np.mean(np.isin(z, ["A", "B"]))),
        hypo=classification(y < 70, p < 70),
        hyper=classification(y > 180, p > 180),
    )


def stratified_metrics(frame):
    strata = {
        group: {key: metrics(g) for key, g in frame.groupby(group)}
        for group in ("cohort", "population", "range_group")
    }
    strata["absolute_change"] = {
        name: metrics(group) if len(group) else None
        for name, group in (
            ("below_70_mgdl", frame[frame.abs_change < 70]),
            ("at_least_70_mgdl", frame[frame.abs_change >= 70]),
        )
    }
    return strata


def evaluate(w, predictions):
    p = w.scaler.inverse(predictions)
    if p.shape != w.y_raw.shape or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    delta = np.ptp(w.x_raw, axis=1)
    population = {
        "weinstock": "T1D",
        "dubosson": "T1D",
        "iglu": "T2D",
        "hall": "non-diagnosed",
        "colas": "non-diagnosed",
        "ShanghaiT2DM": "T2D",
    }
    frame = pd.DataFrame(
        dict(
            horizon_min=w.horizon,
            cohort=w.cohort,
            subject=w.subject,
            segment=w.segment,
            origin=w.origin,
            target_time=w.target_time,
            target_measured=w.measured,
            y_true=w.y_raw,
            y_pred=p,
            input_range=delta,
            abs_change=abs(w.y_raw - w.x_raw[:, -1]),
            range_group=np.select([delta < 60, delta < 120], ["low", "moderate"], default="high"),
            clarke_zone=clarke_zones(w.y_raw, p),
        )
    )
    frame["population"] = frame.cohort.map(population)
    observed = frame.loc[frame.target_measured]
    report = dict(
        pooled=metrics(frame),
        interpolated_targets=len(frame) - len(observed),
        measured_targets_only=metrics(observed) if len(observed) else None,
        measured_strata=stratified_metrics(observed) if len(observed) else None,
        threshold_counting_unit="one forecast target per window, without episode merging",
        window_sha256=w.digest(),
        **stratified_metrics(frame),
    )
    return frame, report
