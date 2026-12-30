"""Rebuild and verify the complete allocation and all six sets of windows."""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from data_formatter.base import COHORTS
from data_formatter.utils import SPLIT_SEED, SPLITS, SUBJECT_COUNTS, assert_disjoint
from lib.multimodal_dataset import (
    HISTORY,
    HORIZONS,
    STRIDE,
    load_all_splits,
    partition_digest,
    source_hashes,
    source_windows,
    subject_manifest,
)


def audit(folder, out):
    parts, scaler = load_all_splits(folder)
    report = dict(
        source_sha256=source_hashes(folder),
        split_seed=SPLIT_SEED,
        unit="subject",
        cohort_counts={
            k: dict(zip(SPLITS, counts, strict=True)) for k, counts in SUBJECT_COUNTS.items()
        },
        subject_partition_sha256=partition_digest(parts),
        train_minmax=asdict(scaler),
        history=HISTORY,
        stride=STRIDE,
        windows={},
    )
    subjects = {k: {seg.subject for seg in v} for k, v in parts.items()}
    assert_disjoint(subjects)
    report["subjects"] = {k: len(v) for k, v in subjects.items()}
    traces = defaultdict(list)
    for pool in SPLITS:
        for seg in parts[pool]:
            key = hashlib.sha256(seg.time.tobytes() + seg.glucose.tobytes()).digest()
            traces[key].append(pool)
    cross_group = sum(len(set(pools)) > 1 for pools in traces.values())
    if cross_group:
        raise ValueError("A complete time-stamped recording crosses partitions")
    report["duplicate_segments_within_group"] = {
        pool: sum(pools.count(pool) - 1 for pools in traces.values() if pool in pools)
        for pool in SPLITS
    }
    report["cross_group_identical_timed_segments"] = cross_group
    rows = []
    for h in HORIZONS:
        windows = {k: source_windows(parts, k, scaler, h) for k in SPLITS}
        ids = {k: set(w.subject.tolist()) for k, w in windows.items()}
        assert_disjoint(ids)
        if subjects != ids:
            raise ValueError(f"Participant missing from eligible windows for {h} min")
        report["windows"][h] = {k: dict(n=len(w), sha256=w.digest()) for k, w in windows.items()}
        for cohort in COHORTS:
            row = dict(minutes=h, cohort=cohort)
            members = {}
            for name, w in windows.items():
                mask = w.cohort == cohort
                members[name] = set(w.subject[mask])
                row[name + "_subjects"] = len(members[name])
                row[name + "_windows"] = int(mask.sum())
                row[name + "_observed_targets"] = int(w.measured[mask].sum())
            if tuple(len(members[k]) for k in SPLITS) != SUBJECT_COUNTS[cohort]:
                raise ValueError(f"{cohort}: incorrect split at {h} min")
            for left, right in combinations(SPLITS, 2):
                row[left + "_" + right + "_overlap"] = len(members[left] & members[right])
            rows.append(row)
        overlap = sum(len(ids[a] & ids[b]) for a, b in combinations(SPLITS, 2))
        print(h, {k: len(w) for k, w in windows.items()}, "pairwise overlap =", overlap, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(subject_manifest(parts), columns=["cohort", "subject", "split"]).to_csv(
        out / "subjects.csv", index=False
    )
    pd.DataFrame(rows).to_csv(out / "by_cohort.csv", index=False)
    print("Subjects", report["subjects"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("audit"))
    args = p.parse_args()
    audit(args.data, args.out)
