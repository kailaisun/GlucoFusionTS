import unittest

import numpy as np
import pandas as pd

from data_formatter.base import split_records
from data_formatter.utils import SPLITS, SUBJECT_COUNTS, assert_disjoint, split
from lib.multimodal_dataset import HORIZONS, MinMax, Windows, window_rows


def cohort_data():
    # Each participant has two segments and a short gap inside each segment.
    t = pd.date_range("2021-01-01", periods=250, freq="5min")
    return pd.concat(
        [
            pd.DataFrame(
                {"id": person, "gl": np.arange(250) + person * 3.0, "time": t + pd.Timedelta(days=day)}
            ).drop(index=20)
            for person in range(5)
            for day in (0, 2)
        ],
        ignore_index=True,
    )


class PartitionTests(unittest.TestCase):
    def test_separate_participants_including_multiple_segments(self):
        df = cohort_data()
        parts = split_records(df.sample(frac=1, random_state=3), "iglu")
        p = {k: {s.subject for s in v} for k, v in parts.items()}
        assert_disjoint(p)
        self.assertEqual(list(map(len, p.values())), [3, 1, 1])
        self.assertEqual(sum(map(len, parts.values())), 10)
        self.assertEqual(split(range(5), "iglu"), split(list(reversed(range(5))) * 3, "iglu"))
        for k in SPLITS:
            for seg in parts[k]:
                self.assertEqual(seg.glucose[20], (seg.glucose[19] + seg.glucose[21]) / 2)
        self.assertEqual(split(range(5), "iglu")["test"], {2})
        with self.assertRaises(ValueError):
            assert_disjoint(dict(train={1}, val={2}, test={1}))
        with self.assertRaises(ValueError):
            split([1, 2], "iglu")

    def test_unseen_outliers_do_not_change_scaling(self):
        a = cohort_data()
        b = a.copy()
        b.loc[b.id.isin(split(range(5), "iglu")["test"] | split(range(5), "iglu")["val"]), "gl"] = 999.0
        x, y = [split_records(frame, "iglu") for frame in (a, b)]
        scale = MinMax.fit(x["train"])
        self.assertEqual(scale, MinMax.fit(y["train"]))
        self.assertGreater(scale.normalize(y["test"][0].glucose).min(), 1)

    def test_window_clock_and_no_future_inputs(self):
        df = cohort_data()
        missing = df.time.eq(pd.Timestamp("2021-01-01 07:55"))
        a = split_records(df[~missing], "iglu")["train"][0]
        self.assertFalse(a.measured[95])
        for h in HORIZONS:
            windows = list(window_rows([a], h))
            # Origin 95 is interpolated using a future observation. Skip it.
            self.assertEqual(windows[0]["origin"], a.time[107])
            np.testing.assert_array_equal(windows[0]["x_raw"], a.glucose[12:108])
            self.assertEqual(windows[0]["y_raw"], a.glucose[107 + h // 5])
            for w in windows:
                self.assertEqual(w["target_time"] - w["origin"], np.timedelta64(h, "m"))
        with self.assertRaises(ValueError):
            list(window_rows([a], 20))
        with self.assertRaises(ValueError):
            Windows([windows[0], windows[0]], MinMax(0, 300), 90)

    def test_exact_subject_counts_stable_under_reordering_and_model_seeds(self):
        planned = {
            "iglu": (3, 1, 1),
            "colas": (120, 40, 41),
            "dubosson": (5, 1, 1),
            "hall": (33, 12, 11),
            "weinstock": (116, 38, 38),
        }
        self.assertEqual(SUBJECT_COUNTS, planned)
        totals = dict.fromkeys(SPLITS, 0)
        for cohort, counts in planned.items():
            ids = list(range(sum(counts)))
            np.random.seed(42)
            a = split(ids, cohort)
            np.random.seed(7)
            b = split(ids[::-1] * 3, cohort)
            self.assertEqual(a, b)
            self.assertEqual(tuple(len(a[k]) for k in SPLITS), counts)
            self.assertEqual(set.union(*a.values()), set(ids))
            assert_disjoint(a)
            for k in SPLITS:
                totals[k] += len(a[k])
            for bad in (ids[1:], ids + [-1]):
                with self.assertRaisesRegex(ValueError, "eligible subjects"):
                    split(bad, cohort)
        self.assertEqual(totals, dict(train=277, val=92, test=92))

    def test_unknown_cohort_is_not_rounded(self):
        with self.assertRaisesRegex(ValueError, "No subject allocation"):
            split(range(5), "other")
