"""GLUCOBENCH CGM eligibility and linear interpolation within each subject."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import SPLITS, split

# gap threshold (minutes), minimum number of native readings per segment
COHORTS = {
    "weinstock": (45, 240),
    "colas": (45, 192),
    "dubosson": (30, 240),
    "hall": (30, 192),
    "iglu": (45, 240),
}
STEP = np.timedelta64(5, "m")


@dataclass(frozen=True)
class Segment:
    cohort: str
    subject: str
    segment: int
    time: np.ndarray
    glucose: np.ndarray
    measured: np.ndarray


def clean_records(frame, cohort):
    frame = frame.loc[:, ["id", "time", "gl"]].dropna().copy()
    if cohort == "dubosson":
        frame = frame.loc[frame.id != 9].copy()  # GLUCOBENCH exclusion
    frame["time"] = pd.to_datetime(frame.time).dt.round("min")
    frame["gl"] = pd.to_numeric(frame.gl, errors="raise")
    if not np.isfinite(frame.gl).all() or frame.time.isna().any():
        raise ValueError("Invalid CGM or timestamp")
    # Hall has two equal readings in one rounded minute. Never drop unrelated
    # records by positional row number after a dataframe has been reindexed.
    frame = frame.drop_duplicates(["id", "time", "gl"])
    if frame.duplicated(["id", "time"]).any():
        raise ValueError("Conflicting observations for one participant at one time")
    return frame.sort_values(["id", "time"])


def linked_recordings(eligible):
    """Join different source IDs sharing a complete nonconstant native recording."""
    seen = {}
    links = []
    for person, spans in eligible.items():
        for times, values in spans:
            if np.ptp(values) == 0:
                continue
            key = hashlib.sha256(times.tobytes() + values.tobytes()).digest()
            other = seen.setdefault(key, person)
            if other == person:
                continue
            group = {person, other}
            for old in links.copy():
                if old & group:
                    group.update(old)
                    links.remove(old)
            links.append(group)
    return links


def split_records(frame, cohort):
    """Identify eligible segments per person, assign subjects, then interpolate."""
    max_gap, min_readings = COHORTS[cohort]
    eligible = {}
    for person, records in clean_records(frame, cohort).groupby("id", sort=True):
        times = records.time.to_numpy(dtype="datetime64[ns]")
        values = records.gl.to_numpy(dtype=np.float64)
        cuts = np.flatnonzero(np.diff(times) > np.timedelta64(max_gap, "m")) + 1
        spans = [
            (times[a:b], values[a:b])
            for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(times)], strict=True)
            if b - a >= min_readings
        ]
        if spans:
            eligible[person] = spans
    groups = split(eligible, cohort, linked=linked_recordings(eligible))
    owner = {person: pool for pool in SPLITS for person in groups[pool]}
    result = {pool: [] for pool in SPLITS}
    for ordinal, (person, spans) in enumerate(eligible.items()):
        # Cohort-qualified local labels are metadata only. No ID is a model input.
        key = f"{cohort}-{ordinal:04d}"
        for segment, (times, values) in enumerate(spans):
            minutes = (times - times[0]).astype("timedelta64[m]").astype(np.int64)
            grid = np.arange(0, minutes[-1] + 1, 5)
            result[owner[person]].append(
                Segment(
                    cohort,
                    key,
                    segment,
                    times[0] + grid.astype("timedelta64[m]"),
                    np.interp(grid, minutes, values),
                    np.isin(grid, minutes),
                )
            )
    return result


def load_cohort(folder, cohort):
    path = Path(folder) / f"{cohort}.csv"
    return split_records(pd.read_csv(path, usecols=["id", "time", "gl"]), cohort)


class DataFormatter:
    """Tabular view for upstream notebooks. Paper fits use source_windows directly."""

    def __init__(self, cnf, study_file=None):
        from .utils import assert_disjoint

        self.params = cnf
        self.study_file = study_file
        path = Path(cnf["data_csv_path"])
        groups = load_cohort(path.parent, path.stem)
        frames = []
        for pool in SPLITS:
            for seg in groups[pool]:
                frames.append(
                    pd.DataFrame(
                        dict(
                            id=int(seg.subject.rsplit("-", 1)[1]),
                            id_segment=len(frames),
                            time=seg.time,
                            gl=seg.glucose,
                            measured=seg.measured,
                            partition=pool,
                        )
                    )
                )
        self.data = pd.concat(frames, ignore_index=True)
        self.clock = []
        for attr in cnf.get("encoding_params", {}).get("date", []):
            col = f"time_{attr}"
            self.data[col] = getattr(self.data.time.dt, attr).astype(np.float32)
            self.clock.append(col)
        parts = [self.data[self.data.partition == name].copy() for name in SPLITS]
        assert_disjoint({name: set(part.id) for name, part in zip(SPLITS, parts, strict=True)})
        self.train_data, self.val_data, self.test_data = parts
        self.train_idx, self.val_idx, self.test_idx = [part.index.tolist() for part in parts]
        self.scalers = {}
        scale = cnf.get("scaling_params", {}).get("scaler")
        if scale not in (None, "None"):
            if scale != "MinMaxScaler":
                raise ValueError("Only training-set MinMax normalization is supported")
            from sklearn.preprocessing import MinMaxScaler

            scaler = MinMaxScaler().fit(self.train_data[["gl"]].to_numpy())
            for part in parts:
                part["gl"] = scaler.transform(part[["gl"]].to_numpy()).ravel()
            self.scalers["gl"] = scaler

    def reshuffle(self, seed):
        """Model seeds leave the participant partition unchanged."""
        return None

    def get_column(self, column_name):
        return {
            "id": "id",
            "time": "time",
            "sid": "id_segment",
            "target": ["gl"],
            "future_covs": self.clock or None,
            "static_covs": None,
            "dynamic_covs": None,
        }[column_name]
