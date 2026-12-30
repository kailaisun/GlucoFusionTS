"""CPU-only regression tests for subject isolation and paired model inputs."""

import unittest
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import DataLoader

from check_alignment import check_row, reference
from data_formatter.base import STEP, Segment, linked_recordings, split_records
from data_formatter.utils import SPLITS, SUBJECT_COUNTS, assert_disjoint, split
from lib.engine import Inputs
from lib.models import IMAGE_MODELS
from lib.multimodal_dataset import (
    MinMax,
    Windows,
    check_duplicate_histories,
    verify_partition,
    window_rows,
)
from tests.test_partition import cohort_data


def segment(person, seed, size=162, cohort="iglu"):
    # The first forecast is just before midnight, the remainder on the next day.
    time = np.datetime64("2021-01-01T16:00") + np.arange(size) * STEP
    glucose = np.random.default_rng(seed).uniform(45, 235, size)
    return Segment(cohort, person, 0, time, glucose, np.ones(size, dtype=bool))


class IsolationTests(unittest.TestCase):
    def test_transitive_links_are_stable_and_keep_quotas(self):
        original = split(range(5), "iglu")
        a, d, e = sorted(original["train"])
        b, c = next(iter(original["val"])), next(iter(original["test"]))
        s = segment("s", 1)
        t, x = s.time, s.glucose
        future = t + np.timedelta64(2, "D")
        records = {
            a: [(t, x)],
            b: [(t.copy(), x.copy()), (future, x + 1)],
            c: [(future.copy(), x + 1)],
            d: [(future, x)],  # same values, different native timestamps
            e: [(t, x + 1)],
        }
        for order in (records, dict(reversed(records.items()))):
            links = linked_recordings(order)
            self.assertEqual(links, [{a, b, c}])
            groups = split(order, "iglu", linked=links)
            assert_disjoint(groups)
            self.assertEqual(groups["train"], {a, b, c})
            self.assertEqual(groups["val"] | groups["test"], {d, e})
            self.assertEqual(tuple(len(groups[k]) for k in SPLITS), (3, 1, 1))
            self.assertEqual(groups, split(range(5), "iglu", linked=[{a, b, c}]))
        self.assertEqual(split(records, "iglu", linked=[{a, d}]), original)
        for bad in ({a, 99}, {a, b, c, d}):
            with self.assertRaises(ValueError):
                split(records, "iglu", linked=[bad])

    def test_split_records_keeps_duplicate_ids_together_after_row_shuffle(self):
        frame = cohort_data()
        # A linear ramp can repeat across IDs after a stride offset.
        frame["gl"] = np.random.default_rng(21).uniform(60, 220, len(frame))
        groups = split(range(5), "iglu")
        a, b = min(groups["train"]), min(groups["test"])
        frame.loc[frame.id == b, "gl"] = frame.loc[frame.id == a, "gl"].to_numpy()
        owners = []
        for seed in (2, 7):
            parts = split_records(frame.sample(frac=1, random_state=seed), "iglu")
            check_duplicate_histories(parts)
            owners.append({s.subject: k for k in SPLITS for s in parts[k]})
            self.assertEqual(owners[-1][f"iglu-{a:04d}"], owners[-1][f"iglu-{b:04d}"])
        self.assertEqual(owners[0], owners[1])

    def test_partition_checks_all_segments_and_counts(self):
        parts = {k: [] for k in SPLITS}
        for cohort, counts in SUBJECT_COUNTS.items():
            for k, count in zip(SPLITS, counts, strict=True):
                parts[k].extend(segment(f"{cohort}-{k}-{i}", i, cohort=cohort) for i in range(count))
        extra = replace(parts["train"][0], segment=1)
        parts["train"].append(extra)
        verify_partition(parts)
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_partition(dict(parts, test=[*parts["test"], extra]))
        with self.assertRaisesRegex(ValueError, "count"):
            verify_partition(dict(parts, val=parts["val"][:-1]))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            verify_partition(dict(parts, train=[*parts["train"], replace(extra, cohort="colas")]))

    def test_duplicate_prefix_across_ids_and_clocks_despite_different_labels(self):
        for left, right in combinations(SPLITS, 2):
            with self.subTest(left=left, right=right):
                # Only one window at 15 min. Longer horizons alone cannot detect it.
                parts = {k: [segment(k, i, size=99)] for i, k in enumerate(SPLITS)}
                src, dst = parts[left][0], parts[right][0]
                parts[right][0] = replace(dst, time=dst.time + np.timedelta64(1, "D"))
                check_duplicate_histories(parts)
                dst.glucose[:96] = src.glucose[:96]
                self.assertNotEqual(dst.glucose[98], src.glucose[98])
                with self.assertRaisesRegex(ValueError, "Duplicate 96-point"):
                    check_duplicate_histories(parts)

    def test_constant_sensor_limits_require_matching_time(self):
        s = segment("A", 0, size=99)
        s.glucose.fill(40)
        other = replace(s, subject="B")
        parts = dict(train=[s], val=[replace(other, time=s.time + STEP)], test=[])
        check_duplicate_histories(parts)
        parts["val"] = [other]
        with self.assertRaisesRegex(ValueError, "Duplicate 96-point"):
            check_duplicate_histories(parts)


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.s = segment("A", 15)
        self.w = Windows(window_rows([self.s], 90), MinMax(60, 200), 90)
        self.datasets = {name: Inputs(self.w, name) for name in ("seqonly", *IMAGE_MODELS)}

    def test_each_view_and_endpoint_at_both_long_horizons(self):
        for horizon in (75, 90):
            w = Windows(window_rows([self.s], horizon), self.w.scaler, horizon)
            datasets = {name: Inputs(w, name) for name in self.datasets}
            self.assertEqual(len(w), 5)
            for i in range(len(w)):
                start = i * 12
                last = start + 95
                np.testing.assert_array_equal(w.x_raw[i], self.s.glucose[start : last + 1])
                self.assertEqual(w.origin[i], self.s.time[last])
                self.assertEqual(w.target_time[i], self.s.time[last + horizon // 5])
                self.assertEqual(w.y_raw[i], self.s.glucose[last + horizon // 5])
                check_row(w, datasets, i)

    def test_shuffled_batches_keep_images_clocks_and_labels_including_tail(self):
        for model, kind in IMAGE_MODELS.items():
            loader = DataLoader(
                self.datasets[model],
                batch_size=2,
                shuffle=True,
                generator=torch.Generator().manual_seed(7),
            )
            seen, sizes = [], []
            for (seq, rgb, tod), labels in loader:
                sizes.append(len(labels))
                for x, image, clock, y in zip(seq, rgb, tod, labels, strict=True):
                    # Identify a sample by its actual history, independently of sampler order.
                    (i,) = np.flatnonzero(np.all(self.w.x == x.numpy(), axis=1))
                    seen.append(i)
                    np.testing.assert_array_equal(clock.numpy(), self.w.tod[i])
                    self.assertEqual(y.item(), self.w.y[i])
                    pixels = reference(self.w.x[i], kind)
                    recovered = image.numpy().transpose(1, 2, 0) * [0.229, 0.224, 0.225]
                    recovered += [0.485, 0.456, 0.406]
                    np.testing.assert_array_equal(np.rint(recovered * 255), pixels)
            self.assertEqual(sizes, [2, 2, 1])
            self.assertCountEqual(seen, range(5))
            self.assertNotEqual(seen, list(range(5)))

    def test_check_row_detects_an_image_from_another_window(self):
        for model, kind in IMAGE_MODELS.items():
            (x, _, tod), y = self.datasets[model][0]
            (_, wrong, _), _ = self.datasets[model][1]
            bad = {**self.datasets, model: [((x, wrong, tod), y)]}
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Incorrect RGB"):
                check_row(self.w, bad, 0)

    def test_check_row_detects_wrong_sequence_clock_or_label(self):
        (x, rgb, tod), y = self.datasets["glucoimg"][0]
        (x1, _, tod1), y1 = self.datasets["glucoimg"][1]
        for row in (((x1, rgb, tod), y), ((x, rgb, tod1), y), ((x, rgb, tod), y1)):
            with self.assertRaisesRegex(ValueError, "clock or target mismatch"):
                check_row(self.w, dict(self.datasets, glucoimg=[row]), 0)
        with self.assertRaisesRegex(ValueError, "SeqOnly"):
            check_row(self.w, dict(self.datasets, seqonly=[((x,), y1)]), 0)

    def test_inputs_reject_permutations_before_batching(self):
        for field in ("x", "y", "tod", "origin", "target_time", "x_raw", "y_raw"):
            w = Windows(window_rows([self.s], 90), self.w.scaler, 90)
            setattr(w, field, np.roll(getattr(w, field), 1, axis=0))
            for model in ("seqonly", "glucoimg"):
                with (
                    self.subTest(field=field, model=model),
                    self.assertRaisesRegex(ValueError, "alignment"),
                ):
                    Inputs(w, model)
