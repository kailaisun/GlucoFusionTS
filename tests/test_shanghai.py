"""ShanghaiT2DM Section 4.1 tests, including optional local cohort validation."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from lib.shanghai import HORIZONS, load_windows


def recording(n=39, start="2024-01-01"):
    return pd.DataFrame(
        {
            "Date": pd.date_range(start, periods=n, freq="15min"),
            "CGM (mg / dl)": np.arange(n) + 80,
        }
    )


class ShanghaiWindowsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.file = self.folder / "participant_visit1.xlsx"

    def test_causal_interpolation_and_native_targets(self):
        data = recording(43)
        future = [185, 67, 148, 91, 133, 70]
        data.iloc[33:39, 1] = future
        data.to_excel(self.file, index=False)
        for h, y in zip((15, 30, 45, 60, 75, 90), future, strict=True):
            first, second = load_windows(self.folder, h)
            self.assertEqual(first["origin"], np.datetime64("2024-01-01T08:00"))
            self.assertEqual(second["origin"], np.datetime64("2024-01-01T09:00"))
            self.assertEqual(first["target_time"], first["origin"] + np.timedelta64(h, "m"))
            self.assertEqual(first["y_raw"], y)
            np.testing.assert_allclose(first["x_raw"], 112 + np.arange(-95, 1) / 3)
            self.assertEqual(first["x_raw"][-1], 112)

    def test_gap_resets_stride_and_never_synthesizes_a_target(self):
        data = recording(79)
        data.iloc[39, 1] = 451
        data.to_excel(self.file, index=False)
        rows = list(load_windows(self.folder, 15))
        self.assertEqual([r["y_raw"] for r in rows], [113, 153])
        self.assertEqual(rows[1]["origin"] - rows[0]["origin"], np.timedelta64(600, "m"))

    def test_multiple_visits_are_anonymous_and_never_joined(self):
        recording().to_excel(self.file, index=False)
        # Directly adjacent visits must still give two independent windows.
        recording(start="2024-01-01 09:45").to_excel(
            self.folder / "participant_visit2.xlsx", index=False
        )
        recording().to_excel(self.folder / "other_visit1.xlsx", index=False)
        rows = list(load_windows(self.folder, 90))
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r["subject"] for r in rows}), 2)
        self.assertEqual(rows[1]["subject"], rows[2]["subject"])
        for row in rows:
            self.assertRegex(row["subject"], r"^SH[0-9]{3}$")

    def test_every_origin_must_support_90_minutes(self):
        recording(38).to_excel(self.file, index=False)
        with self.assertRaisesRegex(ValueError, "continuous"):
            list(load_windows(self.folder, 15))

    def test_reject_invalid_horizons_units_and_duplicate_measurements(self):
        with self.assertRaisesRegex(ValueError, "horizon"):
            list(load_windows(self.folder, 20))
        data = recording()
        data.rename(columns={"CGM (mg / dl)": "CGM (mmol/L)"}).to_excel(self.file, index=False)
        with self.assertRaisesRegex(ValueError, "mg / dl"):
            list(load_windows(self.folder, 15))
        data.iloc[3, 0] = data.iloc[2, 0]
        data.to_excel(self.file, index=False)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            list(load_windows(self.folder, 15))

    @unittest.skipUnless(os.environ.get("SHANGHAI_T2DM"), "Set SHANGHAI_T2DM to test local data")
    def test_complete_cohort(self):
        folder = Path(os.environ["SHANGHAI_T2DM"])
        reference = None
        for h in HORIZONS:
            rows = list(load_windows(folder, h))
            keys = [(r["subject"], r["origin"]) for r in rows]
            self.assertEqual(len(keys), 26995)
            self.assertEqual(len(set(keys)), len(keys))
            self.assertEqual(len({s for s, _ in keys}), 100)
            if reference is None:
                reference = keys
            self.assertEqual(keys, reference)
            x = np.stack([r["x_raw"] for r in rows])
            self.assertEqual(x.shape, (26995, 96))
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue(all(r["target_time"] - r["origin"] == np.timedelta64(h, "m") for r in rows))


if __name__ == "__main__":
    unittest.main()
