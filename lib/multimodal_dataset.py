"""One source partition and one window definition for all models."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data_formatter.base import COHORTS, STEP, load_cohort
from data_formatter.utils import SPLIT_SEED, SPLITS, SUBJECT_COUNTS, assert_disjoint

HORIZONS = (15, 30, 45, 60, 75, 90)
HISTORY = 96
STRIDE = 12


@dataclass(frozen=True)
class MinMax:
    low: float
    high: float

    @classmethod
    def fit(cls, train_segments):
        low = float(min(s.glucose.min() for s in train_segments))
        high = float(max(s.glucose.max() for s in train_segments))
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError("Invalid source training range")
        return cls(low, high)

    def normalize(self, values):
        return ((np.asarray(values, dtype=np.float64) - self.low) / (self.high - self.low)).astype(
            np.float32
        )

    def inverse(self, values):
        normalized = np.asarray(values, dtype=np.float64)
        raw = normalized * (self.high - self.low) + self.low
        # Recover exact ties in the float32 training representation. Never
        # round ordinary predictions or merge adjacent floating-point values.
        for threshold in (70.0, 180.0):
            raw = np.where(normalized == float(self.normalize(threshold)), threshold, raw)
        return raw


def load_all_splits(folder):
    parts = {name: [] for name in SPLITS}
    for cohort in COHORTS:
        allocated = load_cohort(folder, cohort)
        actual = tuple(len({s.subject for s in allocated[name]}) for name in SPLITS)
        if actual != SUBJECT_COUNTS[cohort]:
            raise ValueError(f"{cohort}: unexpected participant counts {actual}")
        for name in SPLITS:
            parts[name].extend(allocated[name])
    verify_partition(parts)
    check_duplicate_histories(parts)
    return parts, MinMax.fit(parts["train"])


def verify_partition(parts):
    """Check ownership across every segment before serving any split."""
    owners = {name: {s.subject for s in segments} for name, segments in parts.items()}
    assert_disjoint(owners)
    for name in SPLITS:
        keys = {(seg.cohort, seg.subject) for seg in parts[name]}
        if len(keys) != len(owners[name]) or {k[0] for k in keys} != set(SUBJECT_COUNTS):
            raise ValueError("Missing cohort or ambiguous participant alias")
        for cohort, quota in SUBJECT_COUNTS.items():
            if sum(c == cohort for c, _ in keys) != quota[SPLITS.index(name)]:
                raise ValueError(f"Incorrect participant count for {cohort} in {name}")


def check_duplicate_histories(parts):
    """Longer horizons are subsets of the shortest horizon's available inputs."""
    owners = {}
    for name in SPLITS:
        for row in window_rows(parts[name], min(HORIZONS)):
            x = row["x_raw"]
            # Constant readings at different times can reflect a sensor limit.
            key = (hashlib.sha256(x.tobytes()).digest(), row["origin"] if np.ptp(x) == 0 else None)
            if owners.setdefault(key, name) != name:
                raise ValueError("Duplicate 96-point CGM history across partitions")


def subject_manifest(parts):
    """Stable local aliases. Each row describes one person, regardless of segment count."""
    rows = sorted({(s.cohort, s.subject, name) for name in SPLITS for s in parts[name]})
    if len(rows) != len({subject for _, subject, _ in rows}):
        raise ValueError("Subject assigned more than once")
    if len(rows) != sum(map(sum, SUBJECT_COUNTS.values())):
        raise ValueError("Incomplete subject manifest")
    return rows


def partition_digest(parts):
    spec = {"seed": SPLIT_SEED, "members": subject_manifest(parts)}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def source_windows(parts, name, scaler, horizon):
    """Refuse to silently lose or transfer participants at a given horizon."""
    verify_partition(parts)
    if scaler != MinMax.fit(parts["train"]):
        raise ValueError("MinMax must be fitted on the source training partition")
    windows = Windows(window_rows(parts[name], horizon), scaler, horizon)
    expected = {(seg.cohort, seg.subject) for seg in parts[name]}
    if set(zip(windows.cohort, windows.subject, strict=True)) != expected:
        raise ValueError(f"{name}: participant assignment changed at {horizon} min")
    return windows


def source_hashes(folder):
    return {ds: hashlib.sha256((Path(folder) / f"{ds}.csv").read_bytes()).hexdigest() for ds in COHORTS}


def window_rows(segments, horizon):
    if horizon not in HORIZONS:
        raise ValueError(f"Invalid forecast horizon {horizon}")
    steps = horizon // 5
    for seg in segments:
        if not np.all(np.diff(seg.time) == STEP):
            raise ValueError("Non-contiguous 5-minute segment")
        for i in range(0, len(seg.time) - HISTORY - steps + 1, STRIDE):
            origin = i + HISTORY - 1
            # A measured endpoint ensures that all interpolated inputs are
            # supported exclusively by readings available by forecast time.
            if not seg.measured[origin]:
                continue
            target = origin + steps
            yield dict(
                subject=seg.subject,
                cohort=seg.cohort,
                segment=seg.segment,
                origin=seg.time[origin],
                target_time=seg.time[target],
                x_raw=seg.glucose[i : origin + 1],
                y_raw=seg.glucose[target],
                target_measured=bool(seg.measured[target]),
            )


class Windows:
    """Preserve raw targets for scoring, including exact threshold ties."""

    def __init__(self, rows, scaler, horizon):
        if horizon not in HORIZONS:
            raise ValueError("Unsupported horizon")
        rows = list(rows)
        if not rows:
            raise ValueError("No eligible windows")
        self.horizon = horizon
        self.scaler = scaler
        self.subject = np.array([r["subject"] for r in rows])
        self.cohort = np.array([r.get("cohort", "ShanghaiT2DM") for r in rows])
        self.segment = np.array([r.get("segment", 0) for r in rows])
        self.origin = np.array([r["origin"] for r in rows], dtype="datetime64[ns]")
        self.target_time = np.array([r["target_time"] for r in rows], dtype="datetime64[ns]")
        self.measured = np.array([r.get("target_measured", True) for r in rows])
        self.x_raw = np.stack([r["x_raw"] for r in rows]).astype(np.float64)
        self.y_raw = np.array([r["y_raw"] for r in rows], dtype=np.float64)
        if (
            self.x_raw.shape != (len(rows), HISTORY)
            or self.y_raw.shape != (len(rows),)
            or not np.isfinite(self.x_raw).all()
            or not np.isfinite(self.y_raw).all()
            or not np.all(self.target_time - self.origin == np.timedelta64(horizon, "m"))
        ):
            raise ValueError("Invalid history, horizon or label")
        if len(set(zip(self.subject, self.origin, strict=True))) != len(rows):
            raise ValueError("Duplicate forecast origin within a participant")
        self.x = scaler.normalize(self.x_raw)
        self.y = scaler.normalize(self.y_raw)
        self.tod = self.time_of_day()

    def time_of_day(self):
        minute = self.origin.astype("datetime64[m]").astype(np.int64) % 1440
        angle = 2 * np.pi * minute / 1440
        return np.column_stack((np.sin(angle), np.cos(angle))).astype(np.float32)

    def check_alignment(self):
        """Reject a separately permuted sequence, clock or target before batching."""
        if (
            not np.array_equal(self.x, self.scaler.normalize(self.x_raw))
            or not np.array_equal(self.y, self.scaler.normalize(self.y_raw))
            or not np.array_equal(self.tod, self.time_of_day())
            or not np.all(self.target_time - self.origin == np.timedelta64(self.horizon, "m"))
        ):
            raise ValueError("History, time of day or label is out of alignment")

    def __len__(self):
        return len(self.y_raw)

    def digest(self):
        h = hashlib.sha256()
        for array in (self.subject, self.origin, self.target_time, self.x_raw, self.y_raw):
            h.update(np.ascontiguousarray(array).tobytes())
        return h.hexdigest()
