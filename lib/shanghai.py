"""ShanghaiT2DM external windows, in mg/dL, with observed 15-minute targets.

The caller applies a fixed source-training scaler and frozen model weights.
The common-origin policy, hourly stride and 30–450 mg/dL quality filter
follow the Shanghai evaluation implementation. Section 4.1 specifies the
sampling intervals, length, historical interpolation and measured targets.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = (15, 30, 45, 60, 75, 90)
_SAMPLE = np.timedelta64(15, "m")
_HISTORY = np.arange(-480, 1, 15)
_GRID = np.arange(-475, 1, 5)
_STRIDE = 4


def _records(path: Path) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Read a recording at a time, skipping non-CGM sheets in the workbooks."""
    found = False
    with pd.ExcelFile(path) as book:
        for sheet in book.sheet_names:
            data = book.parse(sheet)
            columns = {"".join(str(c).lower().split()): c for c in data}
            if "date" not in columns or "cgm(mg/dl)" not in columns:
                continue
            found = True
            frame = pd.DataFrame(
                {
                    "time": pd.to_datetime(data[columns["date"]], errors="coerce"),
                    "mgdl": pd.to_numeric(data[columns["cgm(mg/dl)"]], errors="coerce"),
                }
            ).dropna()
            frame = frame.loc[frame.mgdl.between(30, 450)].drop_duplicates()
            if frame.time.duplicated().any():
                raise ValueError("Conflicting CGM values at one Shanghai timestamp")
            frame = frame.sort_values("time")
            yield frame.time.to_numpy("datetime64[ns]"), frame.mgdl.to_numpy(np.float32)
    if not found:
        raise ValueError("Shanghai workbook requires Date and CGM (mg / dl) columns")


def load_windows(folder: Path, horizon: int) -> Iterator[dict]:
    """Yield the requested horizon at origins valid for *all* six horizons.

    Each visit is a separate recording. Workbooks with the same prefix before
    the first underscore represent one participant. Only local aliases leave
    this function. They are stable across horizons for the same set of files.
    """
    if not isinstance(horizon, (int, np.integer)) or horizon not in HORIZONS:
        raise ValueError(f"Shanghai horizon must be one of {HORIZONS} minutes")
    paths = sorted(
        p
        for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in {".xls", ".xlsx"} and not p.name.startswith("~$")
    )
    if not paths:
        raise FileNotFoundError("No ShanghaiT2DM workbooks found")

    aliases = {}
    seen = set()
    for path in paths:
        participant = path.stem.partition("_")[0]
        subject = aliases.setdefault(participant, f"SH{len(aliases) + 1:03d}")
        for times, values in _records(path):
            boundaries = np.flatnonzero(np.diff(times) != _SAMPLE) + 1
            for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, times.size], strict=True):
                # 33 native readings span 480 minutes. The last 96 five-minute
                # grid points end at the observed origin and span 475 minutes.
                first = start + len(_HISTORY) - 1
                for i in range(first, stop - max(HORIZONS) // 15, _STRIDE):
                    origin = times[i]
                    if (subject, origin) in seen:
                        raise ValueError("Repeated forecast origin for one Shanghai participant")
                    seen.add((subject, origin))
                    history = values[i - len(_HISTORY) + 1 : i + 1]
                    target = i + int(horizon) // 15
                    yield {
                        "x_raw": np.interp(_GRID, _HISTORY, history).astype(np.float32),
                        "y_raw": float(values[target]),
                        "subject": subject,
                        "origin": origin,
                        "target_time": times[target],
                    }
    if not seen:
        raise ValueError("No continuous Shanghai record supports all six horizons")
